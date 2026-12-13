"""Train and load the two SVM classifiers on the audited training split."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import tempfile

import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from machine_sound import dsp
from machine_sound.data import validate_rows

LABELS = ('good', 'broken', 'heavyload')
CONFIG = {'sample_rate': dsp.SAMPLE_RATE, 'window_samples': dsp.WINDOW_SAMPLES,
          'fft_size': dsp.FFT_SIZE, 'hop': dsp.HOP, 'mel_bands': 64, 'mfcc_count': 20,
          'peak_blocks': 16, 'peak_block_samples': 8192, 'peak_median_width': 31}
ARTIFACT_VERSION = 1


def train(manifest: Path, out: Path) -> None:
    manifest, out = Path(manifest), Path(out)
    raw = manifest.read_bytes()
    with manifest.open(newline='', encoding='utf-8') as f:
        all_rows = list(csv.DictReader(f))
    validate_rows(all_rows)
    rows = [row for row in all_rows if row['split'] == 'train']
    if not rows or set(row['label'] for row in rows) != set(LABELS):
        raise ValueError('training split must contain all three known classes')
    mfcc, peaks, labels = [], [], []
    for row in rows:
        payload = (manifest.parent / row['path']).read_bytes()
        if hashlib.sha256(payload).hexdigest() != row['sha256']:
            raise ValueError('training WAV SHA-256 mismatch')
        items, lengths = dsp.windows_with_lengths(dsp.decode(payload))
        for window, length in zip(items, lengths):
            mfcc.append(dsp.mfcc_vector(window))
            peaks.append(dsp.spectral_peaks(window, valid_samples=length))
            labels.append(row['label'])
    pipelines = {
        'svm': (make_pipeline(StandardScaler(), SVC(C=1, kernel='rbf', gamma='scale')), mfcc),
        'spectral': (SVC(C=1, kernel='linear'), peaks),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, (model, features) in pipelines.items():
        model.fit(np.stack(features), labels)
        artifact = {'artifact_version': ARTIFACT_VERSION, 'kind': name, 'model': model,
                    'labels': LABELS, 'dsp_version': dsp.DSP_VERSION, 'dsp_config': CONFIG,
                    'manifest_sha256': hashlib.sha256(raw).hexdigest()}
        with tempfile.NamedTemporaryFile(dir=out, suffix='.joblib', delete=False) as f:
            temp = Path(f.name)
        try:
            joblib.dump(artifact, temp)
            temp.replace(out / f'{name}.joblib')
        finally:
            temp.unlink(missing_ok=True)


class SoundSVM:
    def __init__(self, artifact: dict):
        self.kind = artifact['kind']
        self.model = artifact['model']
        self.manifest_sha256 = artifact['manifest_sha256']

    def predict_windows(self, windows: np.ndarray, lengths: list[int] | None = None) -> list[str]:
        """Predict windows; pass original sample lengths for right-padded windows.

        Omitting lengths treats every window as a full three seconds. Use
        dsp.windows_with_lengths to preserve lengths after silent windows are skipped.
        """
        samples = np.asarray(windows)
        if samples.ndim != 2 or samples.shape[1] != dsp.WINDOW_SAMPLES or not len(samples):
            raise ValueError('expected nonempty array of audio windows')
        lengths = [dsp.WINDOW_SAMPLES] * len(samples) if lengths is None else lengths
        if len(lengths) != len(samples):
            raise ValueError('window lengths mismatch')
        features = [dsp.mfcc_vector(x) if self.kind == 'svm' else dsp.spectral_peaks(x, length)
                    for x, length in zip(samples, lengths)]
        return self.model.predict(np.stack(features)).tolist()


def load_model(path: Path, expected_kind: str | None = None) -> SoundSVM:
    """Only load trusted, locally generated joblib files; pickle can execute code."""
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or artifact.get('artifact_version') != ARTIFACT_VERSION:
        raise ValueError('unknown artifact format')
    if artifact.get('dsp_version') != dsp.DSP_VERSION or artifact.get('dsp_config') != CONFIG:
        raise ValueError('DSP version or configuration mismatch')
    if tuple(artifact.get('labels', ())) != LABELS or artifact.get('kind') not in ('svm', 'spectral'):
        raise ValueError('model classes or kind mismatch')
    if expected_kind is not None and artifact['kind'] != expected_kind:
        raise ValueError('model kind mismatch')
    if set(artifact['model'].classes_) != set(LABELS):
        raise ValueError('model classes mismatch')
    return SoundSVM(artifact)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/manifest.csv'))
    parser.add_argument('--out', type=Path, default=Path('artifacts'))
    args = parser.parse_args()
    train(args.manifest, args.out)
    print(f'Trained svm and spectral models in {args.out}')


if __name__ == '__main__':
    main()
