"""Shared WAV decoding, windowing and deterministic spectral features."""
from __future__ import annotations

import argparse
import csv
import io
from math import gcd
from pathlib import Path
import struct

import numpy as np
import soundfile as sf
from scipy.fft import dct, rfft
from scipy.signal import resample_poly
from scipy.ndimage import median_filter

SAMPLE_RATE = 44100
WINDOW_SAMPLES = 3 * SAMPLE_RATE
FFT_SIZE = 2048
HOP = 1024
DSP_VERSION = '1'
_HANN = np.hanning(FFT_SIZE).astype(np.float32)
_HZ = np.fft.rfftfreq(FFT_SIZE, 1 / SAMPLE_RATE)
_MEL_EDGES = 700 * (np.geomspace(1, 1 + SAMPLE_RATE / 1400, 66) - 1)
_LEFT, _MID, _RIGHT = (a[:, None] for a in (_MEL_EDGES[:-2], _MEL_EDGES[1:-1], _MEL_EDGES[2:]))
_FILTERS = np.maximum(0, np.minimum((_HZ - _LEFT) / (_MID - _LEFT), (_RIGHT - _HZ) / (_RIGHT - _MID))).astype(np.float32)


def decode(wav: bytes) -> np.ndarray:
    """Decode 1–30 seconds of mono or stereo WAV into mono float32 at 44.1 kHz."""
    if len(wav) < 12 or wav[:4] != b'RIFF' or wav[8:12] != b'WAVE':
        raise ValueError('input is not a RIFF WAV')
    if struct.unpack_from('<I', wav, 4)[0] + 8 > len(wav):
        raise ValueError('truncated WAV')
    try:
        with sf.SoundFile(io.BytesIO(wav)) as source:
            if source.format not in ('WAV', 'WAVEX') or source.channels not in (1, 2):
                raise ValueError('WAV must have one or two channels')
            if source.samplerate <= 0 or not 1 <= source.frames / source.samplerate <= 30:
                raise ValueError('WAV duration must be from 1 to 30 seconds')
            sr = source.samplerate
            expected_frames = source.frames
            samples = source.read(dtype='float32', always_2d=True)
            if len(samples) != expected_frames:
                raise ValueError('truncated WAV data')
    except (RuntimeError, sf.LibsndfileError) as exc:
        raise ValueError('invalid WAV') from exc
    if not np.isfinite(samples).all():
        raise ValueError('non-finite samples')
    samples = samples.mean(axis=1, dtype=np.float32)
    if sr != SAMPLE_RATE:
        factor = gcd(sr, SAMPLE_RATE)
        samples = resample_poly(samples, SAMPLE_RATE // factor, sr // factor).astype(np.float32)
    if not np.isfinite(samples).all() or np.sqrt(np.mean(samples.astype(np.float64) ** 2)) < 1e-5:
        raise ValueError('WAV contains silence or invalid samples')
    return samples.astype(np.float32, copy=False)


def windows_with_lengths(x: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Return normalized windows and their original lengths, excluding silence."""
    samples = np.asarray(x, dtype=np.float32)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError('expected finite mono samples')
    result = []
    lengths = []
    for offset in range(0, len(samples), WINDOW_SAMPLES):
        segment = samples[offset:offset + WINDOW_SAMPLES]
        peak = np.max(np.abs(segment))
        if peak == 0:
            continue
        padded = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        padded[:len(segment)] = segment / peak
        result.append(padded)
        lengths.append(len(segment))
    if not result:
        raise ValueError('no non-silent windows')
    return np.stack(result), lengths


def windows(x: np.ndarray) -> np.ndarray:
    """Split into normalized three-second windows, padding the last at the right."""
    return windows_with_lengths(x)[0]


def _window(x: np.ndarray) -> np.ndarray:
    samples = np.asarray(x, dtype=np.float32)
    if samples.shape != (WINDOW_SAMPLES,) or not np.isfinite(samples).all():
        raise ValueError('expected one finite three-second window')
    return samples


def spectrum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    samples = _window(x)
    return np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE), np.abs(rfft(samples))


def logmel(x: np.ndarray) -> np.ndarray:
    samples = _window(x)
    frames = np.lib.stride_tricks.sliding_window_view(samples, FFT_SIZE)[::HOP]
    power = np.abs(rfft(frames * _HANN, axis=1)) ** 2
    return np.log(np.maximum(power @ _FILTERS.T, 1e-10)).T


def mfcc_vector(x: np.ndarray) -> np.ndarray:
    mfcc = dct(logmel(x).T, type=2, norm='ortho', axis=1)[:, :20]
    return np.concatenate((mfcc.mean(axis=0), mfcc.std(axis=0)))


def spectral_peaks(x: np.ndarray, valid_samples: int = WINDOW_SAMPLES) -> np.ndarray:
    """Narrow spectral peaks matching the pilot, excluding empty padded blocks."""
    samples = _window(x)
    frames = samples[:16 * 8192].reshape(16, 8192)
    if not 1 <= valid_samples <= WINDOW_SAMPLES:
        raise ValueError('invalid original window length')
    if valid_samples < WINDOW_SAMPLES:
        frames = frames[np.any(frames != 0, axis=1)]
    if len(frames) == 0:
        return np.zeros(4097, dtype=np.float64)
    power = np.abs(rfft(frames * np.hanning(8192), axis=1)) ** 2
    spec = np.log(np.maximum(np.median(power, axis=0), 1e-12))
    peaks = np.maximum(0, spec - median_filter(spec, size=31))
    return peaks / max(1e-12, np.linalg.norm(peaks))


def save_examples(manifest: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = {'good': 'Норма', 'broken': 'Неисправность', 'heavyload': 'Высокая нагрузка'}
    with manifest.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    out.mkdir(parents=True, exist_ok=True)
    for label, title in labels.items():
        paths = sorted(row['path'] for row in rows if row['split'] == 'train' and row['label'] == label)
        if not paths:
            raise ValueError(f'no train audio for {label}')
        x = windows(decode((manifest.parent / paths[0]).read_bytes()))[0]
        hz, magnitude = spectrum(x)
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
        axes[0].plot(hz, magnitude, linewidth=0.6)
        axes[0].set(xlabel='Частота, Гц', ylabel='Амплитуда', title=f'FFT: {title}')
        times = (np.arange(logmel(x).shape[1]) * HOP + FFT_SIZE / 2) / SAMPLE_RATE
        mesh = axes[1].pcolormesh(times, _MEL_EDGES[1:-1], logmel(x), shading='nearest')
        axes[1].set(xlabel='Время, с', ylabel='Частота, Гц', title=f'Log-Mel: {title}')
        fig.colorbar(mesh, ax=axes[1], label='Логарифм мощности')
        fig.savefig(out / f'{label}.png', dpi=140)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example', action='store_true', help='save FFT and Mel plots for each class')
    parser.add_argument('--manifest', type=Path, default=Path('data/manifest.csv'))
    parser.add_argument('--out', type=Path, default=Path('reports/examples'))
    args = parser.parse_args()
    if args.example:
        save_examples(args.manifest, args.out)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
