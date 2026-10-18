import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS

import pytest

import inference_adk_qat_root_disk_run as recovery


def setup(tmp_path):
    spec = tmp_path / 'spec.json'
    spec.write_text(json.dumps(dict(prepared=str(tmp_path), recovery_min_free_bytes=450 * 2**30)))
    return spec, tmp_path / 'worker'


def test_success_preserves_native_worker_arguments_and_restores_process_state(tmp_path, monkeypatch):
    spec, output = setup(tmp_path)
    monkeypatch.setattr(recovery.shutil, 'disk_usage', lambda _: NS(free=500 * 2**30))
    calls = []
    monkeypatch.setattr(recovery.runpy, 'run_path', lambda worker, **kwargs: calls.append((worker, list(sys.argv), kwargs)))
    previous = sys.argv
    recovery.run(spec, output)
    assert sys.argv is previous
    assert calls[0][1][1:] == ['--spec', str(spec), '--output', str(output)]
    assert calls[0][2] == dict(run_name='__main__')
    assert not (tmp_path / 'recovery_disk_stop.json').exists()


def test_crossing_floor_cannot_be_reported_as_success_after_native_return(tmp_path, monkeypatch):
    spec, output = setup(tmp_path)
    values = iter([500 * 2**30, 449 * 2**30])
    monkeypatch.setattr(recovery.shutil, 'disk_usage', lambda _: NS(free=next(values)))
    signals = []
    monkeypatch.setattr(recovery.os, 'kill', lambda *args: signals.append(args))

    def native_return(*args, **kwargs):
        deadline = time.monotonic() + 3
        while not signals and time.monotonic() < deadline:
            time.sleep(.01)
        assert signals

    monkeypatch.setattr(recovery.runpy, 'run_path', native_return)
    with pytest.raises(RuntimeError, match='do not qualify'):
        recovery.run(spec, output)
    event = json.loads((tmp_path / 'recovery_disk_stop.json').read_text())
    assert event['available_bytes'] == 449 * 2**30
    assert signals == [(recovery.os.getpid(), recovery.signal.SIGTERM)]
