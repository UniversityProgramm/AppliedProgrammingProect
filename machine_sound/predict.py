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
    parser.add_argument('--model', choices=('svm', 'spectral', 'cnn', 'all'), default='svm')
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts'))
    args = parser.parse_args()
    names = ('svm', 'spectral', 'cnn') if args.model == 'all' else (args.model,)
    models = {}
    for name in names:
        if name == 'cnn':
            from machine_sound.cnn import load_model as load_cnn
            model = load_cnn(args.artifacts / 'cnn.pt')
        else:
            model = load_model(args.artifacts / f'{name}.joblib', expected_kind=name)
        models[name] = model
    if len({model.manifest_sha256 for model in models.values()}) != 1:
        raise ValueError('model manifest hashes differ')
    results = {name: predict_file(args.wav, model) for name, model in models.items()}
    print(json.dumps(results if args.model == 'all' else {'model': args.model, 'label': results[args.model]}))


if __name__ == '__main__':
    main()
