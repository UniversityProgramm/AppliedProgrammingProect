import io
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from machine_sound.service import create_app


def wav():
    out = io.BytesIO()
    t = np.arange(44100) / 44100
    sf.write(out, 0.5 * np.sin(2 * np.pi * 440 * t), 44100, format='WAV')
    return out.getvalue()


class Model:
    def __init__(self, label):
        self.label = label
    def predict_windows(self, windows, lengths):
        return [self.label] * len(windows)


@pytest.fixture
def client(monkeypatch):
    from machine_sound import service
    models = {'svm': Model('good'), 'spectral': Model('good'), 'cnn': Model('broken')}
    monkeypatch.setattr(service, 'load_bundle', lambda *args: models)
    with TestClient(create_app()) as client:
        yield client


def test_disagreement(client):
    assert client.get('/ready').status_code == 200
    response = client.post('/predict', files={'file': ('test.wav', wav(), 'audio/wav')})
    assert response.status_code == 200
    assert response.json() == {'svm': 'good', 'spectral': 'good', 'cnn': 'broken',
                               'agreement': False, 'duration_s': 1.0, 'warnings': ['disagreement']}


def test_bad_wav_and_size(client):
    response = client.post('/predict', files={'file': ('bad.wav', b'bad', 'audio/wav')})
    assert response.status_code == 422 and response.json()['error'] == 'invalid_wav'
    response = client.post('/predict', files={'file': ('big.wav', b'x' * (16 * 1024 * 1024 + 1), 'audio/wav')})
    assert response.status_code == 413 and response.json()['error'] == 'file_too_large'


def test_no_weights(tmp_path):
    with TestClient(create_app(artifacts=tmp_path, manifest=tmp_path/'missing.csv')) as client:
        assert client.get('/ready').status_code == 503
        assert client.post('/predict', files={'file': ('a.wav', wav())}).status_code == 503


def test_missing_or_wrong_field(client):
    for files in ({'other': ('x.wav', wav())}, [('file', ('a.wav', wav())), ('file', ('b.wav', wav()))]):
        response = client.post('/predict', files=files)
        assert response.status_code == 422 and response.json()['error'] == 'invalid_upload'


@pytest.mark.parametrize('which', ['svm', 'cnn'])
def test_corrupt_weights_unavailable(tmp_path, monkeypatch, which):
    import hashlib
    import pickle
    from machine_sound import service
    manifest = tmp_path / 'manifest.csv'
    manifest.write_text('manifest')
    valid = SimpleNamespace(manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    def corrupt(*args, **kwargs):
        raise pickle.UnpicklingError('corrupt artifact')
    monkeypatch.setattr(service, 'load_svm', corrupt if which == 'svm' else lambda *args, **kwargs: valid)
    monkeypatch.setattr(service, 'load_cnn', corrupt if which == 'cnn' else lambda *args, **kwargs: valid)
    with TestClient(create_app(artifacts=tmp_path, manifest=manifest)) as client:
        assert client.get('/ready').status_code == 503
        assert client.post('/predict', files={'file': ('a.wav', wav())}).status_code == 503


def test_streamed_oversize_and_no_upload_logging(client, monkeypatch, caplog):
    from machine_sound import service
    monkeypatch.setattr(service, 'MAX_FILE_BYTES', 64)
    monkeypatch.setattr(service, 'MAX_REQUEST_BYTES', 65536)
    marker = b'PRIVATE_UPLOAD_MARKER'
    def body():
        yield b'--boundary\r\nContent-Disposition: form-data; name="file"; filename="PRIVATE_UPLOAD_MARKER.wav"\r\n\r\n'
        yield marker * 5
        yield b'\r\n--boundary--\r\n'
    response = client.post('/predict', content=body(), headers={'Content-Type': 'multipart/form-data; boundary=boundary'})
    assert response.status_code == 413
    assert marker.decode() not in caplog.text


def test_malformed_multipart_does_not_log_private_input(client, caplog):
    body = b'PRIVATE_UPLOAD_MARKER malformed body'
    with caplog.at_level('WARNING'):
        response = client.post('/predict', content=body,
                               headers={'Content-Type': 'multipart/form-data; boundary=secret-boundary'})
    assert response.status_code == 422
    assert 'PRIVATE_UPLOAD_MARKER' not in caplog.text
    assert not any('boundary character' in record.message for record in caplog.records)


def test_manifest_mismatch_makes_service_unready(tmp_path, monkeypatch):
    import hashlib
    from machine_sound import service
    manifest = tmp_path / 'manifest.csv'
    manifest.write_text('manifest')
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    valid = SimpleNamespace(manifest_sha256=digest)
    stale = SimpleNamespace(manifest_sha256='different')
    monkeypatch.setattr(service, 'load_svm', lambda *args, **kwargs: valid)
    monkeypatch.setattr(service, 'load_cnn', lambda *args, **kwargs: stale)
    with TestClient(create_app(artifacts=tmp_path, manifest=manifest)) as client:
        assert client.get('/ready').status_code == 503
        assert client.post('/predict', files={'file': ('a.wav', wav())}).status_code == 503


def test_model_failure_is_not_reported_as_invalid_wav(monkeypatch):
    from machine_sound import service
    class BrokenModel:
        def predict_windows(self, windows, lengths):
            raise ValueError('bad model')
    monkeypatch.setattr(service, 'load_bundle', lambda *args: {k: BrokenModel() for k in ('svm', 'spectral', 'cnn')})
    with TestClient(create_app()) as client:
        response = client.post('/predict', files={'file': ('valid.wav', wav())})
        assert response.status_code == 503
        assert client.get('/ready').status_code == 503
        assert response.json()['error'] == 'models_unavailable'
