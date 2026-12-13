"""Audit the official IDMT v1 split and build a deterministic local manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
from collections import Counter
from pathlib import Path, PurePosixPath
import re
import tempfile
import wave
import zipfile

ARCHIVE_MD5 = '88e30729a12090b5df38198795518ea5'
LABELS = ('good', 'broken', 'heavyload')
FIELDS = ('path', 'split', 'source_id', 'label', 'condition', 'clip_index', 'sample_rate', 'frames', 'sha256')
EXPECTED = {
    'train': {'total': 357, 'sources': 3, 'labels': {'good': 105, 'broken': 124, 'heavyload': 128}},
    'test': {'total': 2021, 'sources': 27, 'labels': {'good': 669, 'broken': 665, 'heavyload': 687}},
}


def source_id(path: str) -> str:
    p = PurePosixPath(path)
    match = re.fullmatch(r'(.+)_([0-9]+)\.wav', p.name, re.IGNORECASE)
    if not match or p.parent.name in ('', '.', '..'):
        raise ValueError(f'invalid clip path: {path}')
    return f'{p.parent.name}/{match.group(1)}'


def validate_rows(rows: list[dict]) -> None:
    for key in ('source_id', 'sha256'):
        parts = [{r[key] for r in rows if r['split'] == split} for split in ('train', 'test')]
        overlap = parts[0] & parts[1]
        if overlap:
            name = 'source' if key == 'source_id' else 'SHA-256'
            raise ValueError(f'{name} overlap between splits: {sorted(overlap)[:3]}')


def _digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _check_counts(rows: list[dict]) -> None:
    if EXPECTED is None:
        return
    actual = {}
    for split in ('train', 'test'):
        part = [r for r in rows if r['split'] == split]
        actual[split] = {'total': len(part), 'sources': len({r['source_id'] for r in part}),
                         'labels': {label: sum(r['label'] == label for r in part) for label in LABELS}}
    if actual != EXPECTED:
        raise ValueError(f'dataset counts mismatch: expected {EXPECTED}; got {actual}')
    print(f'Dataset audit: {actual}; overlapping source IDs and SHA-256: 0')


def build_manifest(archive: Path, dest: Path) -> Path:
    archive, dest = Path(archive), Path(dest)
    actual_md5 = _digest(archive, 'md5')
    if actual_md5 != ARCHIVE_MD5:
        raise ValueError(f'archive MD5 mismatch: expected {ARCHIVE_MD5}, got {actual_md5}')
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(prefix='.manifest-', dir=dest) as temp:
        infos = z.infolist()
        names = [i.filename for i in infos]
        if len(set(names)) != len(names):
            raise ValueError('duplicate archive path')
        relevant = {}
        for info in infos:
            p = PurePosixPath(info.filename)
            if p.is_absolute() or '..' in p.parts or '\\' in info.filename:
                raise ValueError(f'unsafe archive path: {info.filename}')
            if info.is_dir():
                continue
            indices = [i for i, part in enumerate(p.parts) if part in ('train', 'test', 'train_cut', 'test_cut')]
            if not indices:
                continue
            i = indices[-1]
            rel = p.parts[i:]
            if len(rel) == 3 and rel[-1].lower().endswith('.wav'):
                key = '/'.join(rel)
                if key in relevant:
                    raise ValueError(f'duplicate dataset path: {key}')
                relevant[key] = info
        for key in sorted(k for k in relevant if k.startswith(('train_cut/', 'test_cut/'))):
            p = PurePosixPath(key)
            split = p.parts[0].removesuffix('_cut')
            label = p.parts[1].split('_', 1)[-1]
            if label not in LABELS:
                raise ValueError(f'unknown class: {p.parts[1]}')
            sid = source_id(key)
            parent = f'{split}/{sid}.wav'
            if parent not in relevant:
                raise ValueError(f'missing source WAV: {parent}')
            clip_index = int(p.stem.rsplit('_', 1)[1])
            payload = z.read(relevant[key])  # zipfile verifies CRC
            try:
                with wave.open(io.BytesIO(payload), 'rb') as wav:
                    channels, sample_width, sr, frames = wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()
                    contents = wav.readframes(frames)
                if channels != 1 or sample_width != 2 or sr != 44100 or frames != 132300 or len(contents) != frames * channels * sample_width:
                    raise ValueError('expected mono PCM16, 44100 Hz, 3 seconds')
            except (wave.Error, EOFError) as exc:
                raise ValueError(f'invalid WAV: {key}') from exc
            target = Path(temp, 'audio', *p.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            rows.append({'path': f'audio/{key}', 'split': split, 'source_id': sid,
                         'label': label, 'condition': sid.split('/', 1)[1], 'clip_index': clip_index,
                         'sample_rate': sr, 'frames': frames, 'sha256': hashlib.sha256(payload).hexdigest()})
        validate_rows(rows)
        _check_counts(rows)
        parent_hashes = {'train': set(), 'test': set()}
        for split, sid in {(r['split'], r['source_id']) for r in rows}:
            digest = hashlib.sha256()
            with z.open(relevant[f'{split}/{sid}.wav']) as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b''):
                    digest.update(chunk)
            parent_hashes[split].add(digest.hexdigest())
        if parent_hashes['train'] & parent_hashes['test']:
            raise ValueError('source SHA-256 overlap between splits')
        for row in rows:
            target = dest / row['path']
            if not target.resolve().is_relative_to(dest.resolve()):
                raise ValueError(f'unsafe destination path: {row["path"]}')
            if target.exists() and (not target.is_file() or _digest(target, 'sha256') != row['sha256']):
                raise ValueError(f'existing file differs: {row["path"]}')
        for row in rows:
            relative = Path(row['path'])
            target = dest / relative
            if not target.resolve().is_relative_to(dest.resolve()):
                raise ValueError(f'unsafe destination path: {relative}')
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                (Path(temp) / relative).replace(target)
        manifest = dest / 'manifest.csv'
        temporary_manifest = Path(temp) / 'manifest.csv'
        with temporary_manifest.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temporary_manifest.replace(manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('data/raw/IDMT-ISA-ELECTRIC-ENGINE.zip'))
    parser.add_argument('--dest', type=Path, default=Path('data'))
    args = parser.parse_args()
    print(build_manifest(args.archive, args.dest))


if __name__ == '__main__':
    main()
