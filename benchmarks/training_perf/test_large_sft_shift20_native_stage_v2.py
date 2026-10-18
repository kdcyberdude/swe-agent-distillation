import json
import os
import sys

import pytest

from benchmarks.training_perf import large_sft_shift20_native_stage_v2 as worker


def setup(monkeypatch,tmp_path):
    path=tmp_path/'plan.json';path.write_text(json.dumps(dict(shift_stage_CUDA_bootstrap_v2=True,connections=8)))
    output=tmp_path/'output'
    monkeypatch.setattr(sys,'argv',[worker.__file__,'--plan',str(path),'--output',str(output)])
    monkeypatch.setattr(worker.parent,'validate_plan',lambda plan:plan)
    return path,output


def test_first_entry_sets_cuda_knobs_before_native_run_and_preserves_pid(monkeypatch,tmp_path):
    path,output=setup(monkeypatch,tmp_path);calls=[]
    monkeypatch.delenv('LARGE_SFT_SHIFT20_CUDA_READY',raising=False)
    def execute(binary,argv,env):
        calls.append((binary,argv,env));raise RuntimeError('exec captured')
    monkeypatch.setattr(worker.os,'execve',execute)
    monkeypatch.setattr(worker.parent,'run',lambda *args:pytest.fail('native run before CUDA bootstrap'))
    with pytest.raises(RuntimeError,match='exec captured'):worker.main()
    binary,argv,env=calls[0]
    assert binary==sys.executable and argv[1]==worker.__file__ and str(path) in argv
    assert env['CUDA_DEVICE_MAX_CONNECTIONS']==env['CUDA_DEVICE_MAX_COPY_CONNECTIONS']=='8'
    assert env['LARGE_SFT_SHIFT20_CUDA_PID']==str(os.getpid())


def test_foreign_pid_or_wrong_connection_setting_stops_before_native_run(monkeypatch,tmp_path):
    setup(monkeypatch,tmp_path)
    monkeypatch.setenv('LARGE_SFT_SHIFT20_CUDA_READY','8')
    monkeypatch.setenv('LARGE_SFT_SHIFT20_CUDA_PID',str(os.getpid()+1))
    monkeypatch.setattr(worker.parent,'run',lambda *args:pytest.fail('invalid bootstrap ran native case'))
    with pytest.raises(AssertionError):worker.main()
    monkeypatch.setenv('LARGE_SFT_SHIFT20_CUDA_PID',str(os.getpid()))
    monkeypatch.setenv('CUDA_DEVICE_MAX_CONNECTIONS','8');monkeypatch.setenv('CUDA_DEVICE_MAX_COPY_CONNECTIONS','32')
    with pytest.raises(AssertionError):worker.main()


def test_configured_entry_retains_actual_environment_proof(monkeypatch,tmp_path):
    _,output=setup(monkeypatch,tmp_path)
    for key in ('LARGE_SFT_SHIFT20_CUDA_READY','CUDA_DEVICE_MAX_CONNECTIONS','CUDA_DEVICE_MAX_COPY_CONNECTIONS'):monkeypatch.setenv(key,'8')
    monkeypatch.setenv('LARGE_SFT_SHIFT20_CUDA_PID',str(os.getpid()))
    def run(plan,path):path.mkdir();(path/'result.json').write_text(json.dumps(dict(complete=True)))
    monkeypatch.setattr(worker.parent,'run',run)
    worker.main()
    proof=json.loads((output/'result.json').read_text())['shifted_stage_CUDA_bootstrap']
    assert proof['original_PID_preserved']==os.getpid() and set(proof['environment'].values())=={'8'}
