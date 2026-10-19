import errno
import hashlib
import os
from pathlib import Path
import sys

import pytest

pytest.importorskip('swegemma')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'official_adk'))
from readonly_inputs import InputCopies
from swegemma.sandbox.subprocess import SubprocessManager
from swegemma.sandbox import subprocess as sandbox_module
from swegemma.harness.container_setup import extract_snapshot


def test_readonly_input_aliases_keep_private_workspaces_and_native_path_guards(tmp_path, monkeypatch):
    data = Path('/readonly-fixture')
    if not data.exists():
        pytest.skip('Requires the synthetic read-only fixture mount')
    assert os.statvfs(data).f_flag & os.ST_RDONLY
    snapshot = data / 'snapshots/fixture.tgz'
    original = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    monkeypatch.setattr(sandbox_module, 'shutil', InputCopies(data))
    manager = SubprocessManager(base_dir=tmp_path)
    ids = [manager.start() for _ in range(2)]
    original_exec = manager.exec
    checked = []
    def execute(sandbox_id, command, *args, **kwargs):
        if 'tar --no-same-owner' in command and 'fixture.tgz' in command:
            archive = manager.sandboxes[sandbox_id]['tmp'] / snapshot.name
            assert archive.is_symlink() and archive.read_bytes() == snapshot.read_bytes()
            with pytest.raises(OSError) as failure:
                archive.write_bytes(b'must not mutate shared input')
            assert failure.value.errno == errno.EROFS
            checked.append(sandbox_id)
        return original_exec(sandbox_id, command, *args, **kwargs)
    manager.exec = execute
    try:
        for sandbox_id in ids:
            paths = manager.sandboxes[sandbox_id]
            extract_snapshot(manager, sandbox_id, snapshot)
            manager.copy_to(sandbox_id, data / 'wheels', '/wheels/')
            wheel = next(paths['wheels'].rglob('*.whl'))
            assert wheel.is_symlink() and wheel.read_bytes() == (data / 'wheels/fixture.whl').read_bytes()
            with pytest.raises(ValueError, match='Path traversal'):
                manager.copy_to(sandbox_id, snapshot, '/workspace/../../escape.tgz')
        first, second = [manager.sandboxes[i]['workspace'] for i in ids]
        (first / 'code.py').write_text('private edit\n')
        assert (second / 'code.py').read_text() == 'baseline\n'
        control = tmp_path / 'mutable.py'
        control.write_text('mutable input\n')
        manager.copy_to(ids[0], control, '/workspace/mutable.py')
        assert not (first / 'mutable.py').is_symlink()
        (first / 'mutable.py').write_text('private mutable edit\n')
        assert control.read_text() == 'mutable input\n'
        manager.copy_from(ids[0], '/workspace/code.py', tmp_path / 'retained.py')
        assert (tmp_path / 'retained.py').read_text() == 'private edit\n'
    finally:
        for sandbox_id in ids:
            manager.stop(sandbox_id)
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == original
    assert (data / 'wheels/fixture.whl').read_bytes() == b'fixture wheel bytes'
    assert checked == ids
