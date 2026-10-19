import ast
import importlib.util
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import pytest

HERE=Path(__file__).resolve().parent
loader=importlib.util.spec_from_file_location('native_api_state_wrapper48',HERE/'run.py')
run=importlib.util.module_from_spec(loader);loader.loader.exec_module(run)


def test_original_api_request_and_worker_identity_logic_is_unchanged():
    def methods(path):return {n.name:ast.dump(n) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
    old=methods(HERE.parents[2]/'inference_adk_e2b_state_control.py');new=methods(HERE/'controller.py')
    for name in ('screen','compiled_workers'):assert old[name]==new[name]


def test_watchdog_removes_only_exactly_labelled_owned_containers(tmp_path,monkeypatch):
    import hashlib,json
    spec=tmp_path/'spec.json';spec.write_text(json.dumps(dict(label=run.LABEL)))
    job=tmp_path/'benchmarks/results/training_perf/gpu_queue/jobs'/run.LABEL;job.mkdir(parents=True)
    (job/'job.json').write_text(json.dumps(dict(gpus=list(range(6)))))
    monkeypatch.setattr(run,'ROOT',tmp_path);monkeypatch.setenv('TMPDIR',str(job/'tmp'))
    monkeypatch.setattr(sys,'argv',['run','--spec',str(spec),'--spec-sha256',hashlib.sha256(spec.read_bytes()).hexdigest(),'--output',str(tmp_path/'output')])
    calls=[]
    def execute(command,**kwargs):
        calls.append(command)
        if command[0]==sys.executable:raise subprocess.TimeoutExpired(command,620)
    def find(command,**kwargs):
        assert command==['docker','ps','-aq','--filter','label=gemma_swe_inference_job='+run.LABEL]
        return 'owned1\nowned2\n'
    with patch.object(run.signal,'signal'),patch.object(run.subprocess,'run',execute),patch.object(run.subprocess,'check_output',find):
        with pytest.raises(subprocess.TimeoutExpired):run.main()
    assert calls[-1]==['docker','rm','-f','owned1','owned2']
