"""Inspect pinned native one-draft paths without importing Torch or admitting CUDA."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/MTP1_native_feasibility_v502_cache'
IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
EXPECTED={
    'gemma4/speculator.py':'9991210d7babd2caf2cd10797ca8688543dedeafbc3b86bc7c979c1a6ae9f949',
    'autoregressive/speculator.py':'5b97f54e20ddf65b98e939832d050745f67ef43cfa145786da300f1a8322e3c6'}


def main():
    PREP.mkdir(exist_ok=False)
    child="""import hashlib,importlib.util,json,pathlib
root=pathlib.Path(next(iter(importlib.util.find_spec('vllm').submodule_search_locations)))/'v1/worker/gpu/spec_decode'
result={}
for name in ('gemma4/speculator.py','autoregressive/speculator.py'):
 p=root/name
 data=p.read_bytes()
 assert len(data)<128*1024
 result[name]=dict(path=str(p),sha256=hashlib.sha256(data).hexdigest(),source=data.decode())
print(json.dumps(result))
"""
    command=['docker','run','--rm','--pull=never','--runtime=runc','--network=none','--read-only',
        '--cap-drop=ALL','--cpus=1','--cpuset-cpus=26','--memory=256m','--pids-limit=64',
        '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','PYTHONDONTWRITEBYTECODE=1',
        '--entrypoint=/usr/bin/python3',IMAGE,'-B','-c',child]
    process=subprocess.run(command,capture_output=True,text=True,timeout=30,check=True)
    sources=json.loads(process.stdout)
    assert set(sources)==set(EXPECTED)
    for name,row in sources.items():
        assert row['sha256']==EXPECTED[name]==hashlib.sha256(row['source'].encode()).hexdigest()
        target=PREP/'native_sources'/name;target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('x') as stream:stream.write(row['source'])
    gemma=ast.parse(sources['gemma4/speculator.py']['source'])
    cls=next(n for n in gemma.body if isinstance(n,ast.ClassDef) and n.name=='Gemma4Speculator')
    assert [ast.unparse(n) for n in cls.bases]==['AutoRegressiveSpeculator']
    parent=ast.parse(sources['autoregressive/speculator.py']['source'])
    paths=[n.lineno for n in ast.walk(parent) if isinstance(n,ast.If)
        and ast.unparse(n.test)=='self.num_speculative_steps == 1']
    loops=[n.lineno for n in ast.walk(parent) if isinstance(n,ast.For)
        and ast.unparse(n.iter)=='range(1, self.num_speculative_steps)']
    assert len(paths)==3 and len(loops)==2
    result=dict(passed=True,pinned_image=IMAGE,native_sources_sha256=EXPECTED,
        original_Gemma4_proposer_sha_preserved=True,native_parent='AutoRegressiveSpeculator',
        explicit_one_step_branch_lines=sorted(paths),remaining_draft_loop_lines=sorted(loops),
        extraction_command=command,extraction_stdout_sha256=hashlib.sha256(process.stdout.encode()).hexdigest(),
        inspector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        primary_documentation='https://docs.vllm.ai/en/latest/features/speculative_decoding/mtp/#gemma-4-assistant-models',
        checked_UTC_date='2026-10-20',
        documentation_observation='Official Gemma4 E2B assistant example uses num_speculative_tokens1 with method mtp. Its8K example does not qualify our32K workload.',
        measured_cost_evidence=str(BASE/'preparation/MTP2_marginal_draft_v502_cache/acceptance_and_break_even.json'),
        decision='Native pinned source has explicit one-step paths; local existing2/4 guards must not be weakened in place. '
            'Prepare a separate strict one-draft observer/runtime bridge and unchanged M32 five-control/ten-response '
            'model plus committed-position witness on both architectures before any serving proposal. '
            'One-draft speed, full model compatibility,32K execution and quality are unproved.',
        proposed_witness_bounds=dict(GPUs=[0,2],per_job_CPU=4,per_job_queue_RAM_GiB=24,
            per_job_Docker_RAM_GiB=22,per_job_timeout_seconds=420,native_MTP_depth=1,
            original_cases_per_phase=5,phases=2,engine_context_ceiling=32768),
        GPU_work_submitted=False,scope='GPU-hidden stdlib source/AST inspection only. Native proposer and standard verifier remain unchanged. '
            'Neither a CUDA/model compatibility witness, numerical or task-quality result, measured round cost nor a speed forecast.')
    (PREP/'source_feasibility.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,native_one_step_paths=paths,native_remaining_draft_loops=loops,GPU_work_submitted=False)))


if __name__=='__main__':
    main()
