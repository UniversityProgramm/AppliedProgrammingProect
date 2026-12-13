"""Train a CPU CNN on the same audited training windows as the SVMs."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from machine_sound import dsp
from machine_sound.data import validate_rows
from machine_sound.svm import CONFIG, LABELS

SEED = 42
EPOCHS = 20
BATCH_SIZE = 16
LEARNING_RATE = 0.001
ARTIFACT_VERSION = 1


class SoundCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def train(manifest: Path, out: Path) -> None:
    manifest, out = Path(manifest), Path(out)
    raw = manifest.read_bytes()
    with manifest.open(newline='', encoding='utf-8') as f:
        all_rows = list(csv.DictReader(f))
    validate_rows(all_rows)
    rows = [r for r in all_rows if r['split'] == 'train']
    if not rows or set(r['label'] for r in rows) != set(LABELS):
        raise ValueError('training split must contain all three known classes')
    features, labels = [], []
    for row in rows:
        payload = (manifest.parent / row['path']).read_bytes()
        if hashlib.sha256(payload).hexdigest() != row['sha256']:
            raise ValueError('training WAV SHA-256 mismatch')
        for window in dsp.windows(dsp.decode(payload)):
            features.append(dsp.logmel(window))
            labels.append(LABELS.index(row['label']))
    x = np.stack(features).astype(np.float32)
    mean, std = float(x.mean(dtype=np.float64)), float(x.std(dtype=np.float64))
    if std < 1e-8:
        std = 1.0
    x = ((x - mean) / std)[:, None, :, :]
    torch.manual_seed(SEED)
    model = SoundCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    data = TensorDataset(torch.from_numpy(x), torch.tensor(labels, dtype=torch.long))
    loader = DataLoader(data, batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    losses = []
    model.train()
    for epoch in range(EPOCHS):
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(yb)
        avg = total / len(data)
        losses.append(avg)
        print(f'epoch {epoch + 1}/{EPOCHS}: loss={avg:.6f}', flush=True)
    artifact = {'artifact_version': ARTIFACT_VERSION, 'kind': 'cnn', 'state_dict': model.state_dict(),
                'labels': LABELS, 'dsp_version': dsp.DSP_VERSION, 'dsp_config': CONFIG,
                'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'mean': mean, 'std': std,
                'training': {'seed': SEED, 'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
                             'learning_rate': LEARNING_RATE, 'losses': losses}}
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out, suffix='.pt', delete=False) as f:
        temp = Path(f.name)
    try:
        torch.save(artifact, temp)
        temp.replace(out / 'cnn.pt')
    finally:
        temp.unlink(missing_ok=True)


class SoundCNNPredictor:
    def __init__(self, artifact: dict):
        self.mean = artifact['mean']
        self.std = artifact['std']
        self.manifest_sha256 = artifact['manifest_sha256']
        self.model = SoundCNN()
        self.model.load_state_dict(artifact['state_dict'])
        self.model.eval()

    def predict_windows(self, windows: np.ndarray, lengths: list[int] | None = None) -> list[str]:
        samples = np.asarray(windows)
        if samples.ndim != 2 or samples.shape[1] != dsp.WINDOW_SAMPLES or not len(samples):
            raise ValueError('expected nonempty array of audio windows')
        if lengths is not None and len(lengths) != len(samples):
            raise ValueError('window lengths mismatch')
        x = np.stack([dsp.logmel(window) for window in samples]).astype(np.float32)
        x = torch.from_numpy(((x - self.mean) / self.std)[:, None, :, :])
        with torch.inference_mode():
            indices = self.model(x).argmax(dim=1).tolist()
        return [LABELS[i] for i in indices]


def load_model(path: Path) -> SoundCNNPredictor:
    artifact = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(artifact, dict) or artifact.get('artifact_version') != ARTIFACT_VERSION or artifact.get('kind') != 'cnn':
        raise ValueError('unknown CNN artifact format')
    if artifact.get('dsp_version') != dsp.DSP_VERSION or artifact.get('dsp_config') != CONFIG:
        raise ValueError('DSP version or configuration mismatch')
    if tuple(artifact.get('labels', ())) != LABELS:
        raise ValueError('model classes mismatch')
    if not np.isfinite(artifact['mean']) or not np.isfinite(artifact['std']) or artifact['std'] <= 0:
        raise ValueError('invalid training statistics')
    return SoundCNNPredictor(artifact)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/manifest.csv'))
    parser.add_argument('--out', type=Path, default=Path('artifacts'))
    args = parser.parse_args()
    train(args.manifest, args.out)


if __name__ == '__main__':
    main()
