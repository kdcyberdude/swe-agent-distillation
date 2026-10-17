import subprocess

import pytest

from benchmarks.training_perf.inference_mirage_probe import run_container


def test_operation_timeout_removes_owned_container(monkeypatch):
    calls=[]
    def run(command,**kwargs):
        calls.append(command)
        if command==['docker','run']:
            raise subprocess.TimeoutExpired(command,kwargs['timeout'])
    monkeypatch.setattr(subprocess,'run',run)
    with pytest.raises(subprocess.TimeoutExpired):
        run_container(['docker','run'],'owned-probe')
    assert calls==[['docker','run'],['docker','rm','-f','owned-probe']]
