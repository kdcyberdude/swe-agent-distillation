"""Prepare one host-capacity trial after the measured188GiB limit pressure."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sys
import types
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
BASE=HERE.parents[1]
PRIOR=HERE.parent/'mtp4_M32_mem95_state15_v312'
PROFILE=HERE.parent/'mtp4_M32_nsys_v319'
RUNTIME=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_mtp4_M32_mem200_state14_v331')
PORT=21131
LABEL='adk-e2b-qat-MTP4-M32-mem200-state14-20261019-v331'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    audit=read(PRIOR/'closed_audit.json')
    assert audit['valid_short_screen'] and audit['native_speculation_counter_evidence']['all_six_ranks_exercised']
    assert read(PRIOR/'per_gpu_work_v314.json')['passed']
    profile=read(PROFILE/'closed_audit.json')
    assert profile['source_pins_verified']==580 and profile['hardware_artifacts_verified']==21
    assert profile['host']['memory_events_last']['max']-profile['host']['memory_events_first']['max']==427
    assert profile['host']['memory_counter_deltas']['pgscan_direct']==3788800
    assert read(PROFILE/'per_gpu_work_v321.json')['passed']
    prior_job=read(PRIOR/'job.json')
    assert all(sha(Path(p))==d for p,d in prior_job['source_sha256'].items())
    old_profile_job=read(PROFILE/'job.json')
    profile_queue=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/old_profile_job['label']
    learned=Path(read(PROFILE/'run_spec.json')['prepared']).parent/'compaction_state/state.json'
    closed_state=BASE/'runs_mtp4_M32_nsys_v319'/Path(profile['run']).name/'compaction_state.json'
    assert sha(learned)==sha(closed_state)
    assert read(learned)['threshold']==14000 and read(learned)['backoffs']==10
    assert read(profile_queue/'receipt.json')['exit_code']==0
    RUNTIME.mkdir(exist_ok=False)
    prepared=RUNTIME/'prepared'
    shutil.copytree(PRIOR/'prepared_sources',prepared)
    state=RUNTIME/'compaction_state';state.mkdir()
    for target in (state/'state.json',HERE/'compaction_state_initial.json'):
        shutil.copyfile(learned,target);assert sha(target)==sha(learned)
    original=read(PRIOR/'prepared_sources/run-config.json');config=copy.deepcopy(original)
    assert original['memory_gib']==188 and original['cpu_threads']==24
    assert not read(PRIOR/'run_spec.json')['kernel_profile']
    config.update(memory_gib=200,port=PORT,compaction_state_dir=str(state))
    restored=copy.deepcopy(config)
    restored.update({key:original[key] for key in ('memory_gib','port','compaction_state_dir')})
    assert restored==original
    (prepared/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    tool=read(Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/CPU_stack_tool_v331/manifest.json'))
    assert sha(Path(tool['binary']))==tool['binary_sha256']
    tool.update(expected_job_label=LABEL,expected_spec=str(HERE/'run_spec.json'))
    write(HERE/'cpu_stack_plan.json',tool)
    spec=read(PRIOR/'run_spec.json')
    spec.update(prepared=str(prepared),records=str(BASE/'runs_mtp4_M32_mem200_state14_v331'))
    spec['prepared_sources_sha256']['run-config.json']=sha(prepared/'run-config.json')
    spec['cpu_stack_profile']=dict(plan=str(HERE/'cpu_stack_plan.json'),
        output=str(RUNTIME/'warmup_CPU_profiles'),warmup_offset_seconds=300,
        samples=2,seconds_each=5,rate_Hz=49,only_owned_private_PID_namespace=True)
    policy=('One bounded host-capacity trial after audited188GiB limit hits427times and15.52GB '
        'direct page reclaim. Preserve V312 native MTP4/M32/QAT/BF16/standard/V2/uni/async, '
        'DP6/API6/B128/P8192/setup8/.95KV,32K actor/tools/sampling/ledger. Raise only DockerRAM188to200GiB '
        'and copy byte-exact learned14K state from closed V319; fresh namespaces. No new attention tile '
        'or split2 switch. Reserve26queue CPUs for native24CPU quota plus collector headroom; actual '
        'native cpuset follows those26admitted logical CPUs, so no causal memory-only speedup claim. '
        'Queue208GiB includes200GiB Docker and8GiB parent/profiler margin. Two owned five-second49Hz '
        'nonblocking Python stack profiles at warmup+300s, ending before measurement; no GPU profiler, '
        'locals or peer process access.480warm/120measure/1800s total, exclusiveGPUs0–5/no6. '
        'All costs and original numerical/zero-loss paired-quality gates remain; no600s or >50% promotion.')
    spec['user_policy']=policy
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    from inference_adk_qat_mtp_adk import validate_inputs
    validate_inputs(spec,draft_tokens=4)
    module=types.ModuleType('adk_submission');module.VllmConfig=lambda **kwargs:kwargs
    class Server:
        def __init__(self,config,**kwargs):self.config=config
    module.VllmServer=Server
    module.discover_adapters=lambda *args,**kwargs:types.SimpleNamespace(adapters={})
    swe=types.ModuleType('swegemma.config');swe.ALLOWED_ADAPTER_EXTENSIONS=()
    node=next(n for n in ast.parse((prepared/'runtime.py').read_text()).body
        if isinstance(n,ast.FunctionDef) and n.name=='server_objects')
    namespace=dict(SUBMISSION=Path('/submission'))
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(prepared/'runtime.py'),'exec'),namespace)
    with patch.dict(sys.modules,{'adk_submission':module,'swegemma.config':swe}):
        old_server,_=namespace['server_objects'](original)
        new_server,_=namespace['server_objects'](config)
    assert new_server.config==old_server.config
    node=next(n for n in ast.parse((prepared/'benchmark.py').read_text()).body
        if isinstance(n,ast.FunctionDef) and n.name=='docker_command')
    namespace=dict(Path=Path,IMAGE=spec['image'])
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(prepared/'benchmark.py'),'exec'),namespace)
    docker=namespace['docker_command'](config|dict(submission_dir=str(prepared/'mini-swe-submission')),
        prepared,RUNTIME/'CPU_argv_only','unused-mem200-probe')
    assert docker[docker.index('--cpus')+1]=='24' and docker[docker.index('--memory')+1]=='200g'
    assert docker[docker.index('--gpus')+1]=='"device=0,1,2,3,4,5"'
    assert sum(str(x).endswith(':/assistant:ro') for x in docker)==1
    assert config['native_vllm_python']=='/usr/bin/python3' and '--profiler-config' not in config['vllm_extra_args']
    with socket.socket() as probe:probe.bind(('127.0.0.1',PORT))
    write(HERE/'pre_admission_CPU.json',dict(passed=True,actual_runtime_kwargs=new_server.config,
        Docker_argv=docker,model_constructor_unchanged=True,port_bind_close_passed=True,
        learned_state_source=str(learned),learned_state_sha256=sha(learned),learned_state=read(learned),
        scope='Actual immutable constructor/argv functions, ADK construction mocked; no container/GPU/model startup. Native constructor identical. Memory/state/queue-affinity cohort changes declared; no causal speedup claim.'))
    write(HERE/'run_spec.json',spec);shutil.copytree(prepared,HERE/'prepared_sources')
    write(HERE/'admission_decision.json',dict(scope=policy,
        decision='Test whether relaxing the measured host-memory bottleneck improves actual useful work, '
            'and identify hot Python CPU work before further kernel variants.',
        cheaper_evidence='The corrected closed V319 profile shows actual max-limit/reclaim events and '
            '23.22CPU cores; native MTP4/M32 compatibility and original numerical controls are already '
            'qualified. V328 split2 adds no material5090 gain over simpler V315 and regresses4090; no '
            'new arithmetic is selected. Counters cannot identify CPU self-time or prove a capacity gain.',
        cost='Exclusive0–5;26queue CPU/24nativeCPU quota;208GiBqueue/200GiB Docker;480warm+120measure/1800s. '
            'Warmup profiler max1CPU/512MiB per one of two sequential5s samples; no measurements during sampling.',
        limitations='Three resource/state inputs differ from V312. Dynamic histories and warmup observation '
            'cannot prove causal memory-only speedup or task quality; retain all failures and full attempts.'))
    job=copy.deepcopy(prior_job)
    job.update(label=LABEL,cpu_threads=26,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_mtp4_adk.py'),
            '--spec',str(HERE/'run_spec.json'),'--output','{output}'],decision=policy)
    added=[Path(__file__),*[HERE/name for name in ('run_spec.json','admission_decision.json',
        'pre_admission_CPU.json','cpu_stack_plan.json','compaction_state_initial.json')],
        PROFILE/'closed_audit.json',PROFILE/'per_gpu_work_v321.json',closed_state,
        ROOT/'benchmarks/training_perf/inference_adk_qat_cpu_stacks.py',
        ROOT/'benchmarks/training_perf/test_inference_adk_qat_cpu_stacks.py',
        *[p for p in (HERE/'prepared_sources').rglob('*') if p.is_file()]]
    job['source_sha256'].update({str(p):sha(p) for p in added})
    assert all(Path(p).is_relative_to(ROOT) for p in job['source_sha256'])
    write(HERE/'job.json',job)
    print(json.dumps(dict(label=LABEL,source_pins=len(job['source_sha256']),CPU_binding_passed=True)))
