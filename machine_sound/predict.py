"""Classify a WAV with a trusted locally trained SVM artifact."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from machine_sound.dsp import decode, windows_with_lengths
from machine_sound.svm import LABELS, SoundSVM, load_model


def predict_file(path: Path, model: SoundSVM) -> str:
    items, lengths = windows_with_lengths(decode(Path(path).read_bytes()))
    votes = model.predict_windows(items, lengths)
    return max(LABELS, key=votes.count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wav', type=Path)
    parser.add_argument('--model', choices=('svm', 'spectral'), default='svm')
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts'))
    args = parser.parse_args()
    model = load_model(args.artifacts / f'{args.model}.joblib', expected_kind=args.model)
    print(json.dumps({'model': args.model, 'label': predict_file(args.wav, model)}))


if __name__ == '__main__':
    main()
