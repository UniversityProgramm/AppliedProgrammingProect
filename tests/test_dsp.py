import io

import numpy as np
import pytest
import soundfile as sf

from machine_sound.dsp import decode, windows, spectrum, logmel, mfcc_vector


def tone(seconds=3, sr=44100, hz=1000):
    return np.sin(2 * np.pi * hz * np.arange(int(seconds * sr)) / sr).astype(np.float32)


def wav(samples, sr=44100, subtype='PCM_16'):
    out = io.BytesIO()
    sf.write(out, samples, sr, format='WAV', subtype=subtype)
    return out.getvalue()


def test_tone():
    x = windows(decode(wav(tone())))[0]
    hz, amplitude = spectrum(x)
    assert abs(hz[amplitude.argmax()] - 1000) <= 2
    assert mfcc_vector(x).shape == (40,)
    mel = logmel(x)
    assert mel.shape == (64, 128)
    assert np.isfinite(mel).all() and np.isfinite(mfcc_vector(x)).all()


@pytest.mark.parametrize('subtype', ['PCM_16', 'PCM_24'])
def test_stereo_resampling(subtype):
    x = tone(sr=48000)
    decoded = decode(wav(np.column_stack((x, x)), 48000, subtype))
    assert decoded.dtype == np.float32 and len(decoded) == 132300
    hz, amplitude = spectrum(windows(decoded)[0])
    assert abs(hz[amplitude.argmax()] - 1000) <= 2


@pytest.mark.parametrize('seconds, valid, count', [(0.9, False, 0), (1, True, 1), (3, True, 1), (7, True, 3), (31, False, 0)])
def test_duration(seconds, valid, count):
    payload = wav(tone(seconds))
    if not valid:
        with pytest.raises(ValueError):
            decode(payload)
    else:
        assert len(windows(decode(payload))) == count


def test_silence_truncation_and_invalid():
    with pytest.raises(ValueError):
        decode(wav(np.zeros(44100)))
    with pytest.raises(ValueError):
        decode(wav(tone())[:-20])
    with pytest.raises(ValueError):
        decode(b'not a wav')
    with pytest.raises(ValueError):
        windows(np.zeros(132300, dtype=np.float32))


def test_windows_pad_and_skip_silent():
    samples = np.r_[tone(1) * 0.1, np.zeros(44100 * 5), tone(1) * 0.3].astype(np.float32)
    result = windows(samples)
    assert result.shape == (2, 132300)
    assert np.allclose(np.max(np.abs(result), axis=1), 1)
    assert np.all(result[1, 44100:] == 0)


def test_invalid_channels_and_nonfinite():
    with pytest.raises(ValueError):
        decode(wav(np.column_stack([tone(1)] * 3)))
    x = tone(1)
    x[3] = np.nan
    with pytest.raises(ValueError):
        decode(wav(x, subtype='FLOAT'))
    with pytest.raises(ValueError):
        windows(np.array([np.inf], dtype=np.float32))
