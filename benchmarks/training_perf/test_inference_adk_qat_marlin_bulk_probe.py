import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import inference_adk_qat_marlin_bulk_probe as probe
from gpu_queue import UUIDS


def test_bulk_host_timeout_readonly_mount_and_cleanup(tmp_path, monkeypatch):
    # pytest's basetemp for this suite is on Alex, as required by the real host.
    spec = dict(gpu=0, source_sha256={}, work=str(tmp_path / 'work'),
        container='CPU-bulk-argv-only', capture='/CPU-capture', reference='/CPU-reference',
        model='/CPU-model', adapter='/CPU-adapter')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', UUIDS[0])
    commands = []
    def fake_run(command, **kwargs):
        commands.append(command)
        if command[:2] == ['docker', 'run']:
            assert command[command.index('--gpus') + 1] == 'device=' + UUIDS[0]
            assert command[command.index('--cpus') + 1] == '4'
            assert command[command.index('--memory') + 1] == '22g'
            assert kwargs['timeout'] == 140
            assert 'type=bind,src=/CPU-adapter,dst=/adapter,readonly' in command
            assert '/code/inference_adk_qat_marlin_bulk_probe.py' in command
            destination = Path(spec['work']) / 'results'
            destination.mkdir()
            (destination / 'results.json').write_text(json.dumps(dict(passed=True, GPU_UUID=UUIDS[0])))
        return NS(returncode=0)
    monkeypatch.setattr(probe.runtime.subprocess, 'run', fake_run)
    probe.run(spec, tmp_path / 'output', projection=True, worker_script=Path(probe.__file__).name)
    assert len(commands) == 2 and commands[-1] == ['docker', 'rm', '-f', spec['container']]


def test_bulk_host_refuses_4090_before_launch(tmp_path):
    with pytest.raises(ValueError, match='GPU0/SM120'):
        probe.run(dict(gpu=2), tmp_path)
