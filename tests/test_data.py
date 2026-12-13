import pytest

from machine_sound.data import source_id, validate_rows


def test_source_id():
    assert source_id('test_cut/engine1_good/talking_1_10.wav') == 'engine1_good/talking_1'


def test_no_leakage():
    rows = [dict(split='train', source_id='a', sha256='x'),
            dict(split='test', source_id='a', sha256='y')]
    with pytest.raises(ValueError, match='source'):
        validate_rows(rows)
    rows[1]['source_id'] = 'b'
    rows[1]['sha256'] = 'x'
    with pytest.raises(ValueError, match='SHA'):
        validate_rows(rows)


def wav(value):
    import io
    import wave
    output = io.BytesIO()
    with wave.open(output, 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(44100)
        f.writeframes(bytes([value, 0]) * 132300)
    return output.getvalue()


def archive(tmp_path, entries):
    import zipfile
    path = tmp_path / 'fixture.zip'
    with zipfile.ZipFile(path, 'w') as z:
        for name, contents in entries.items():
            z.writestr(name, contents)
    return path


def test_manifest_and_idempotence(tmp_path, monkeypatch):
    import hashlib
    import csv
    from machine_sound import data
    z = archive(tmp_path, {
        'train/engine1_good/pure.wav': wav(1),
        'test/engine1_good/talking_1.wav': wav(2),
        'train_cut/engine1_good/pure_0.wav': wav(1),
        'test_cut/engine1_good/talking_1_10.wav': wav(2),
    })
    monkeypatch.setattr(data, 'ARCHIVE_MD5', hashlib.md5(z.read_bytes()).hexdigest())
    monkeypatch.setattr(data, 'EXPECTED', None)
    path = data.build_manifest(z, tmp_path / 'data')
    first = path.read_bytes()
    assert data.build_manifest(z, tmp_path / 'data').read_bytes() == first
    rows = list(csv.DictReader(first.decode().splitlines()))
    assert [r['source_id'] for r in rows] == ['engine1_good/talking_1', 'engine1_good/pure']
    assert rows[0]['clip_index'] == '10'


def test_missing_source_and_unknown_class(tmp_path, monkeypatch):
    import hashlib
    from machine_sound import data
    z = archive(tmp_path, {'train_cut/engine1_good/pure_0.wav': wav(1)})
    monkeypatch.setattr(data, 'EXPECTED', None)
    monkeypatch.setattr(data, 'ARCHIVE_MD5', hashlib.md5(z.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match='source'):
        data.build_manifest(z, tmp_path / 'data')
    z = archive(tmp_path, {'train_cut/engine4_unknown/pure_0.wav': wav(1)})
    monkeypatch.setattr(data, 'ARCHIVE_MD5', hashlib.md5(z.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match='class'):
        data.build_manifest(z, tmp_path / 'data')


def test_rejects_bad_checksum_and_traversal(tmp_path, monkeypatch):
    import hashlib
    from machine_sound import data
    z = archive(tmp_path, {'../train_cut/engine1_good/pure_0.wav': wav(1)})
    with pytest.raises(ValueError, match='MD5'):
        data.build_manifest(z, tmp_path / 'data')
    monkeypatch.setattr(data, 'ARCHIVE_MD5', hashlib.md5(z.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match='path'):
        data.build_manifest(z, tmp_path / 'data')


def test_existing_audio_is_never_overwritten(tmp_path, monkeypatch):
    import hashlib
    from machine_sound import data
    z = archive(tmp_path, {'train/engine1_good/pure.wav': wav(1),
                           'train_cut/engine1_good/pure_0.wav': wav(1)})
    monkeypatch.setattr(data, 'ARCHIVE_MD5', hashlib.md5(z.read_bytes()).hexdigest())
    monkeypatch.setattr(data, 'EXPECTED', None)
    dest = tmp_path / 'data'
    manifest = data.build_manifest(z, dest)
    previous_manifest = manifest.read_bytes()
    target = dest / 'audio/train_cut/engine1_good/pure_0.wav'
    target.write_bytes(b'old local data')
    with pytest.raises(ValueError, match='existing'):
        data.build_manifest(z, dest)
    assert target.read_bytes() == b'old local data'
    assert manifest.read_bytes() == previous_manifest


@pytest.mark.parametrize('same_source', [True, False])
def test_build_rejects_split_leakage(tmp_path, monkeypatch, same_source):
    import hashlib
    from machine_sound import data
    test_name = 'pure' if same_source else 'other'
    z = archive(tmp_path, {'train/engine1_good/pure.wav': wav(1),
                           f'test/engine1_good/{test_name}.wav': wav(2),
                           'train_cut/engine1_good/pure_0.wav': wav(1),
                           f'test_cut/engine1_good/{test_name}_0.wav': wav(2 if same_source else 1)})
    monkeypatch.setattr(data, 'ARCHIVE_MD5', hashlib.md5(z.read_bytes()).hexdigest())
    monkeypatch.setattr(data, 'EXPECTED', None)
    with pytest.raises(ValueError, match='source' if same_source else 'SHA'):
        data.build_manifest(z, tmp_path / 'data')
    assert not (tmp_path / 'data/manifest.csv').exists()


def test_parent_bytes_cannot_cross_split(tmp_path, monkeypatch):
    import hashlib
    from machine_sound import data
    z = archive(tmp_path, {'train/engine1_good/pure.wav': wav(3),
                           'test/engine1_good/other.wav': wav(3),
                           'train_cut/engine1_good/pure_0.wav': wav(1),
                           'test_cut/engine1_good/other_0.wav': wav(2)})
    monkeypatch.setattr(data, 'ARCHIVE_MD5', hashlib.md5(z.read_bytes()).hexdigest())
    monkeypatch.setattr(data, 'EXPECTED', None)
    with pytest.raises(ValueError, match='source SHA'):
        data.build_manifest(z, tmp_path / 'data')
