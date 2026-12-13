import csv
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pytest
import soundfile as sf

from machine_sound.dsp import decode, windows, spectral_peaks
from machine_sound.svm import train, load_model
from machine_sound.predict import predict_file


def make_data(tmp_path):
    rows = []
    for i, label in enumerate(('good', 'broken', 'heavyload')):
        t = np.arange(44100 * 3) / 44100
        x = 0.5 * np.sin(2 * np.pi * (200 + 400 * i) * t)
        path = tmp_path / f'{label}.wav'
        sf.write(path, x, 44100)
        rows.append(dict(path=path.name, split='train', label=label, source_id=label, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    rows.append(dict(path='does-not-exist.wav', split='test', label='good', source_id='test', sha256='fake-hash'))
    manifest = tmp_path / 'manifest.csv'
    with manifest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['path', 'split', 'label', 'source_id', 'sha256'])
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def test_roundtrip_train_only_and_filename(tmp_path):
    manifest = make_data(tmp_path)
    out = tmp_path / 'models'
    train(manifest, out)
    for variant in ('svm', 'spectral'):
        model = load_model(out / f'{variant}.joblib')
        original = tmp_path / 'good.wav'
        sample = windows(decode(original.read_bytes()))
        assert model.predict_windows(sample) == load_model(out / f'{variant}.joblib').predict_windows(sample)
        renamed = tmp_path / 'different-name.wav'
        renamed.write_bytes(original.read_bytes())
        assert predict_file(original, model) == predict_file(renamed, model)


def test_wrong_dsp_version(tmp_path):
    manifest = make_data(tmp_path)
    train(manifest, tmp_path / 'models')
    path = tmp_path / 'models/svm.joblib'
    artifact = joblib.load(path)
    artifact['dsp_version'] = 'mismatch'
    joblib.dump(artifact, path)
    with pytest.raises(ValueError, match='DSP'):
        load_model(path)


def test_peaks_short_and_full():
    t = np.arange(44100) / 44100
    x = np.zeros(132300, dtype=np.float32)
    x[:44100] = np.sin(2 * np.pi * 1000 * t)
    result = spectral_peaks(x, valid_samples=44100)
    assert result.shape == (4097,) and np.isfinite(result).all()
    assert np.linalg.norm(result) > 0


def test_model_kind_must_match_requested_file(tmp_path):
    import shutil
    manifest = make_data(tmp_path)
    train(manifest, tmp_path / 'models')
    shutil.copyfile(tmp_path / 'models/spectral.joblib', tmp_path / 'models/svm.joblib')
    with pytest.raises(ValueError, match='kind'):
        load_model(tmp_path / 'models/svm.joblib', expected_kind='svm')


def test_train_detects_tampering_and_manifest_leakage(tmp_path):
    import hashlib
    manifest = make_data(tmp_path)
    with manifest.open(newline='') as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows):
        row['source_id'] = f'source-{i}'
        row['sha256'] = hashlib.sha256((tmp_path / row['path']).read_bytes()).hexdigest() if row['split'] == 'train' else 'test-sha'
    def save():
        with manifest.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['path', 'split', 'label', 'source_id', 'sha256'])
            writer.writeheader()
            writer.writerows(rows)
    save()
    (tmp_path / 'good.wav').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='SHA'):
        train(manifest, tmp_path / 'models')
    rows[-1]['source_id'] = rows[0]['source_id']
    save()
    with pytest.raises(ValueError, match='source'):
        train(manifest, tmp_path / 'models')


def test_full_window_keeps_silent_blocks():
    from scipy.fft import rfft
    from scipy.ndimage import median_filter
    x = np.zeros(132300, dtype=np.float32)
    x[:8192] = np.sin(2 * np.pi * 1000 * np.arange(8192) / 44100)
    blocks = x[:16 * 8192].reshape(16, 8192)
    power = np.abs(rfft(blocks * np.hanning(8192), axis=1)) ** 2
    spec = np.log(np.maximum(np.median(power, axis=0), 1e-12))
    peaks = np.maximum(0, spec - median_filter(spec, size=31))
    expected = peaks / max(1e-12, np.linalg.norm(peaks))
    np.testing.assert_array_equal(spectral_peaks(x), expected)


def test_window_lengths_skip_silent():
    from machine_sound.dsp import windows_with_lengths
    x = np.r_[np.ones(132300), np.zeros(132300), np.ones(44100)].astype(np.float32)
    result, lengths = windows_with_lengths(x)
    assert result.shape == (2, 132300)
    assert lengths == [132300, 44100]


def test_short_file_passes_lengths_to_spectral_model(tmp_path):
    from machine_sound.dsp import windows_with_lengths
    manifest = make_data(tmp_path)
    train(manifest, tmp_path / 'models')
    t = np.arange(44100) / 44100
    path = tmp_path / 'short.wav'
    sf.write(path, 0.5 * np.sin(2 * np.pi * 600 * t), 44100)
    model = load_model(tmp_path / 'models/spectral.joblib', expected_kind='spectral')
    samples, lengths = windows_with_lengths(decode(path.read_bytes()))
    assert lengths == [44100]
    expected = model.predict_windows(samples, lengths)
    assert predict_file(path, model) == expected[0]
