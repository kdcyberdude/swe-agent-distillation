import hashlib
import os
from pathlib import Path
import struct
import pytest

from benchmarks.training_perf import large_sft_marlin_resource_prepare as prepare


def test_readonly_admission_refuses_before_any_file_write(monkeypatch):
    monkeypatch.setattr(prepare.subprocess,'check_output',lambda *args,**kwargs:'ro,relatime\n')
    def unexpected(*args,**kwargs):raise AssertionError('Unexpected file write')
    with monkeypatch.context() as scope:
        for name in ('write_bytes','write_text','mkdir','open'):scope.setattr(Path,name,unexpected)
        with pytest.raises(AssertionError,match='Restore writable artifact'):prepare.prepare()


def test_reboot_device_refresh_preserves_header_and_file_identity(tmp_path):
    path=tmp_path/'model.safetensors';header=b'{"a":1}'
    path.write_bytes(struct.pack('<Q',len(header))+header);s=path.stat()
    old=dict(path=str(path),bytes=s.st_size,stat=[s.st_dev+1,s.st_ino,s.st_size,s.st_mtime_ns],header_sha256=hashlib.sha256(header).hexdigest())
    assert prepare.identity(old)['stat']==[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]
    path.write_bytes(struct.pack('<Q',len(header))+b'{"a":2}');os.utime(path,ns=(s.st_atime_ns,s.st_mtime_ns))
    with pytest.raises(AssertionError,match='header changed'):prepare.identity(old)
