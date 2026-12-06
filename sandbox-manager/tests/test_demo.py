"""Demo injection tool (app/demo.py): bytes are rewritten, nothing is loaded."""
import pickle
import pickletools
import zipfile

import pytest

from app.demo import inject, payload


def first_ops(raw):
    ops = []
    for op, arg, _ in pickletools.genops(raw):
        ops.append((op.name, arg))
        if op.name == 'STOP':
            break
    return ops


def test_payload_is_only_os_system_id():
    assert first_ops(payload() + pickle.dumps(1, protocol=2))[:6] == [
        ('PROTO', 2), ('GLOBAL', 'os system'), ('BINUNICODE', 'id'), ('TUPLE1', None), ('REDUCE', None), ('POP', None)]


def test_legacy_checkpoint_gets_payload_in_front(tmp_path):
    source = tmp_path / 'legacy.bin'
    source.write_bytes(pickle.dumps(119547037146038801333356, protocol=2) + b'rest-of-file')
    target = inject(source, tmp_path / 'out.bin')
    raw = target.read_bytes()
    assert raw.startswith(payload()) and raw.endswith(source.read_bytes())


def test_zip_checkpoint_only_data_pkl_changes(tmp_path):
    source = tmp_path / 'zip.bin'
    with zipfile.ZipFile(source, 'w') as archive:
        archive.writestr('model/data.pkl', pickle.dumps({'w': 1}, protocol=2))
        archive.writestr('model/data/0', b'\x00' * 8)
    target = inject(source, tmp_path / 'out.bin')
    with zipfile.ZipFile(source) as before, zipfile.ZipFile(target) as after:
        assert after.read('model/data.pkl') == payload() + before.read('model/data.pkl')
        assert after.read('model/data/0') == before.read('model/data/0')


def test_refuses_to_overwrite_or_inject_non_checkpoints(tmp_path):
    other = tmp_path / 'notes.txt'
    other.write_text('hello')
    with pytest.raises(ValueError):
        inject(other, tmp_path / 'x.bin')
    existing = tmp_path / 'exists.bin'
    existing.write_bytes(b'')
    with pytest.raises(FileExistsError):
        inject(other, existing)
