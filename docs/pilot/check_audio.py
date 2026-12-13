"""Разовая проверка реализуемости. Аргумент — корень распакованного архива IDMT."""
from pathlib import Path
import sys

import numpy as np
from scipy.fft import dct, rfft
from scipy.io.wavfile import read
from scipy.ndimage import median_filter
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

LABELS = ["good", "broken", "heavyload"]
SR, N, HOP = 44100, 2048, 1024
hz = np.fft.rfftfreq(N, 1 / SR)
edges = 700 * (np.geomspace(1, 1 + SR / 1400, 66) - 1)
left, mid, right = (a[:, None] for a in (edges[:-2], edges[1:-1], edges[2:]))
filters = np.maximum(0, np.minimum((hz-left)/(mid-left), (right-hz)/(right-mid))).astype("f")
window = np.hanning(N).astype("f")


def features(path):
    sr, samples = read(path)
    assert sr == SR and samples.shape == (3*SR,) and samples.dtype == np.int16
    x = samples.astype("f")
    x /= max(1, np.abs(x).max())
    if spectral:
        # Разведочная проверка устойчивых тонов на фоне широкополосного шума.
        frames = x[:16*8192].reshape(16, 8192)
        power = np.abs(rfft(frames * np.hanning(8192), axis=1))**2
        spectrum = np.log(np.maximum(np.median(power, axis=0), 1e-12))
        peaks = np.maximum(0, spectrum - median_filter(spectrum, size=31))
        return peaks / max(1e-12, np.linalg.norm(peaks))
    frames = np.lib.stride_tricks.sliding_window_view(x, N)[::HOP]
    power = np.abs(rfft(frames * window, axis=1))**2
    logmel = np.log(np.maximum(power @ filters.T, 1e-10))
    mfcc = dct(logmel, type=2, norm="ortho", axis=1)[:, :20]
    return np.r_[mfcc.mean(0), mfcc.std(0)]


def load(root, split, expected):
    paths = sorted((root / split).glob("*/*.wav"))
    assert len(paths) == expected, (split, len(paths))
    y = np.array([p.parent.name.split("_", 1)[1] for p in paths])
    groups = np.array([p.parent.name + "/" + p.stem.rsplit("_", 1)[0] for p in paths])
    assert set(y) == set(LABELS)
    return np.stack([features(p) for p in paths]), y, groups


def report(title, y, pred):
    print(title, len(y), "accuracy", round(accuracy_score(y, pred), 4),
          "macro_f1", round(f1_score(y, pred, labels=LABELS, average="macro"), 4))
    print(confusion_matrix(y, pred, labels=LABELS))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    spectral = "--spectral" in sys.argv[2:]
    train, labels, train_ids = load(root, "train_cut", 357)
    test, truth, ids = load(root, "test_cut", 2021)
    assert len(set(train_ids)) == 3 and len(set(ids)) == 27
    assert set(train_ids).isdisjoint(ids)
    model = make_pipeline(StandardScaler(), SVC(C=1, kernel="rbf", gamma="scale"))
    if spectral:
        model = SVC(C=1, kernel="linear")
    model.fit(train, labels)
    pred = model.predict(test)
    report("clips", truth, pred)
    y_source, votes = [], []
    for group in sorted(set(ids)):
        mask = ids == group
        assert len(set(truth[mask])) == 1
        y_source.append(truth[mask][0])
        votes.append(max(LABELS, key=list(pred[mask]).count))
        print(group, mask.sum(), votes[-1], round(np.mean(pred[mask] == truth[mask]), 3))
    report("recordings", y_source, votes)
