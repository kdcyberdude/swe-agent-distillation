import hashlib
import json
from pathlib import Path

import pytest

import inference_adk_qat_cpu_stacks as profiler
from inference_adk_qat_cpu_stacks import command,run,select_targets


def test_selection_preserves_birth_time_and_separates_owned_roles():
    before={p:dict(pid=p,start_ticks=p,CPU_ticks=1,comm=c) for p,c in
        ((1,'EngineCore_DP0'),(2,'python3'),(3,'python3'))}
    after={p:r|dict(CPU_ticks=8) for p,r in before.items()}
    after[3]['start_ticks']=99
    rows,selected=select_targets(before,after,{1})
    assert {r['pid'] for r in rows}=={1,2}
    assert [(label,row['pid']) for label,row in selected]==[('engine',1),('other_python',2)]


def test_profiler_is_bounded_to_private_namespace_without_gpu_or_locals(tmp_path):
    argv=command('/tool',tmp_path,'a'*64,17,[24,25],'engine')
    assert '--pid=container:'+'a'*64 in argv and '--runtime=runc' in argv
    assert '--gpus' not in argv and '--locals' not in argv and '--nonblocking' in argv
    assert argv[argv.index('--duration')+1]=='5' and argv[argv.index('--rate')+1]=='49'
    assert '--cpuset-cpus=24,25' in argv and '--cap-add=SYS_PTRACE' in argv
    assert '--group-add='+str(tmp_path.stat().st_gid) in argv
    assert [arg for arg in argv if arg.startswith('--cap-add=')]==['--cap-add=SYS_PTRACE']
    for identity,pid in (('other',17),('a'*64,0)):
        with pytest.raises(ValueError):command('/tool',tmp_path,identity,pid,[24,25],'engine')


@pytest.mark.parametrize('wrong_label',[True,False])
def test_other_job_or_stale_collector_is_rejected_before_pid_access(tmp_path,wrong_label):
    binary=tmp_path/'binary';binary.write_bytes(b'fixture')
    source=Path(profiler.__file__).resolve()
    recipe=dict(label='other' if wrong_label else 'owned',source_sha256={str(source):'0'*64})
    job=tmp_path/'job';job.mkdir();(job/'job.json').write_text(json.dumps(recipe))
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(binary=str(binary),
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),expected_job_label='owned')))
    with pytest.raises(AssertionError):run(job,plan,tmp_path/'output')
