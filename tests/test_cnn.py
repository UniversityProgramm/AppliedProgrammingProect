import csv
import hashlib

import numpy as np
import pytest
import soundfile as sf
import torch

from machine_sound.cnn import SoundCNN, load_model, train
from machine_sound.dsp import decode, windows_with_lengths


torch.set_num_threads(1)


def test_shape_loss_and_roundtrip(tmp_path):
    torch.manual_seed(42)
    net = SoundCNN()
    assert net(torch.zeros(2, 1, 64, 128)).shape == (2, 3)
    inputs = torch.randn(4, 1, 64, 128)
    labels = torch.tensor([0, 0, 0, 0])
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    loss = torch.nn.CrossEntropyLoss()
    start = loss(net(inputs), labels).item()
    for _ in range(5):
        opt.zero_grad()
        loss(net(inputs), labels).backward()
        opt.step()
    assert loss(net(inputs), labels).item() < start
    net.eval()
    expected = net(inputs).detach()
    path = tmp_path / 'state.pt'
    torch.save(net.state_dict(), path)
    other = SoundCNN()
    other.load_state_dict(torch.load(path, weights_only=True))
    other.eval()
    torch.testing.assert_close(other(inputs), expected)


def test_train_only_integrity_and_predict(tmp_path, monkeypatch):
    from machine_sound import cnn
    rows = []
    for i, label in enumerate(('good', 'broken', 'heavyload')):
        t = np.arange(44100) / 44100
        path = tmp_path / f'{label}.wav'
        sf.write(path, np.sin(2 * np.pi * (200 + 400 * i) * t) * 0.5, 44100)
        rows.append(dict(path=path.name, split='train', label=label, source_id=label,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    rows.append(dict(path='missing.wav', split='test', label='good', source_id='test', sha256='fake'))
    manifest = tmp_path / 'manifest.csv'
    with manifest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['path', 'split', 'label', 'source_id', 'sha256'])
        writer.writeheader(); writer.writerows(rows)
    monkeypatch.setattr(cnn, 'EPOCHS', 1)
    train(manifest, tmp_path / 'models')
    model = load_model(tmp_path / 'models/cnn.pt')
    x, lengths = windows_with_lengths(decode((tmp_path / 'good.wav').read_bytes()))
    assert model.predict_windows(x, lengths)[0] in ('good', 'broken', 'heavyload')
    (tmp_path / 'good.wav').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='SHA'):
        train(manifest, tmp_path / 'models')


def test_all_rejects_mixed_manifests_before_prediction(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from machine_sound import cnn, predict
    monkeypatch.setattr(predict, 'load_model', lambda *args, **kwargs: SimpleNamespace(manifest_sha256='first'))
    monkeypatch.setattr(cnn, 'load_model', lambda *args, **kwargs: SimpleNamespace(manifest_sha256='different'))
    called = []
    monkeypatch.setattr(predict, 'predict_file', lambda *args: called.append(True) or 'good')
    monkeypatch.setattr(sys, 'argv', ['predict', str(tmp_path / 'input.wav'), '--model', 'all'])
    with pytest.raises(ValueError, match='manifest'):
        predict.main()
    assert called == []
