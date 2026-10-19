"""Add the existing bounded CUDA capture to V312 without changing serving math."""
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
BASE=HERE.parents[1]
ROOT=HERE.parents[5]
PRIOR=HERE.parent/'mtp4_M32_mem95_state15_v312'
PROFILE=HERE.parent/'mtp_uni_nsys_v261'
RUNTIME=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_mtp4_M32_nsys_v319')
PORT=21119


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
    assert audit['valid_short_screen'] and not audit['sustained_600seconds']
    assert audit['native_speculation_counter_evidence']['all_six_ranks_exercised']
    assert read(PRIOR/'per_gpu_work_v314.json')['passed']
    assert read(PRIOR/'warmup_context_readout.json')['full_campaign_context_failure_count']==1
    job=read(PRIOR/'job.json')
    assert all(sha(Path(p))==d for p,d in job['source_sha256'].items())
    previous_profile=read(PROFILE/'closed_audit.json')
    assert previous_profile['valid_short_screen'] and previous_profile['hardware_artifacts_verified']==21
    profile_job=read(PROFILE/'job.json')
    for name in ('nsys_python.py','nsys_config.json'):
        path=PROFILE/'prepared_sources'/name
        assert sha(path)==profile_job['source_sha256'][str(path)]
    RUNTIME.mkdir(exist_ok=False)
    prepared=RUNTIME/'prepared'
    shutil.copytree(PRIOR/'prepared_sources',prepared)
    for name in ('nsys_python.py','nsys_config.json'):
        shutil.copyfile(PROFILE/'prepared_sources'/name,prepared/name)
    (prepared/'nsys_python.py').chmod(0o755)
    assert '--duration=5' in read(prepared/'nsys_config.json')['flags']
    benchmark=prepared/'benchmark.py'
    source=benchmark.read_text()
    old="'-v', f'{prepared}:/reproduction:ro', '-v', f'{directory}:/kaggle/working',"
    extra="\n            '-v', '/home/kd/.local/opt/nvidia/nsight-systems/2026.3.2:/nsys:ro',"
    assert source.count(old)==1 and '/nsys:ro' not in source
    derived=source.replace(old,old+extra)
    assert derived.replace(old+extra,old)==source
    ast.parse(derived)
    benchmark.write_text(derived)
    state=RUNTIME/'compaction_state'
    state.mkdir()
    for target in (state/'state.json',HERE/'compaction_state_initial.json'):
        shutil.copyfile(PRIOR/'compaction_state_initial.json',target)
        assert sha(target)==sha(PRIOR/'compaction_state_initial.json')
    original=read(PRIOR/'prepared_sources/run-config.json')
    config=copy.deepcopy(original)
    assert config['native_vllm_python']=='/usr/bin/python3'
    assert config['gpu_memory_utilization']==.95 and '--profiler-config' not in config['vllm_extra_args']
    config.update(port=PORT,compaction_state_dir=str(state),native_vllm_python='/reproduction/nsys_python.py')
    config['vllm_extra_args']+=['--profiler-config',json.dumps(dict(profiler='cuda'))]
    inverse=copy.deepcopy(config)
    inverse.update({k:original[k] for k in ('port','compaction_state_dir','native_vllm_python')})
    inverse['vllm_extra_args']=inverse['vllm_extra_args'][:-2]
    assert inverse==original
    (prepared/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    spec=read(PRIOR/'run_spec.json')
    spec.update(prepared=str(prepared),records=str(BASE/'runs_mtp4_M32_nsys_v319'),kernel_profile=True)
    spec['prepared_sources_sha256'].update({n:sha(prepared/n) for n in
        ('benchmark.py','run-config.json','nsys_python.py','nsys_config.json')})
    policy=('Profile the exact V312 native MTP4/standard/QAT/BF16/M32/local2D/V2/uni/async '
        'DP6/API6/B128/P8192/setup8/.95KV policy and byte-exact initial15K compaction state. '
        'The original V312 warmup context failure remains binding; this is diagnostic, not promotion. '
        'Only add the existing supervised5s process-tree CUDA/graph capture and fresh namespaces. '
        'Keep original32K actor tasks/tools/sampling, assistant, useful-work ledger and all costs. '
        '480s warmup+120s observation,24CPU/188GiB Docker/208GiB queue/1800s total,exclusive GPUs0–5. '
        'No GPU6, arithmetic/precision change, task-accuracy, causal speedup,600s or >50% qualification.')
    spec['user_policy']=policy
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    from inference_adk_qat_mtp_adk import validate_inputs
    validate_inputs(spec,draft_tokens=4)
    module=types.ModuleType('adk_submission')
    module.VllmConfig=lambda **kwargs:kwargs
    class Server:
        def __init__(self,config,**kwargs):
            self.config=config
        def build_cmd(self):
            return ['/usr/bin/python3','-m','vllm.entrypoints.openai.api_server']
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
    inverse=copy.deepcopy(new_server.config)
    assert inverse['extra_args'][-2:]==config['vllm_extra_args'][-2:]
    inverse['extra_args']=inverse['extra_args'][:-2]
    assert inverse==old_server.config
    native_command=new_server.build_cmd()
    assert native_command[0]=='/reproduction/nsys_python.py'
    assert [old_server.build_cmd()[0],*native_command[1:]]==old_server.build_cmd()
    node=next(n for n in ast.parse(benchmark.read_text()).body
        if isinstance(n,ast.FunctionDef) and n.name=='docker_command')
    namespace=dict(Path=Path,IMAGE=spec['image'])
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(benchmark),'exec'),namespace)
    docker=namespace['docker_command'](config|dict(submission_dir=str(prepared/'mini-swe-submission')),
        prepared,RUNTIME/'CPU_argv_only','unused-mtp4-M32-profile')
    assert docker[docker.index('--cpus')+1]=='24' and docker[docker.index('--memory')+1]=='188g'
    assert docker[docker.index('--gpus')+1]=='"device=0,1,2,3,4,5"'
    assert sum(str(x).endswith(':/assistant:ro') for x in docker)==1
    assert sum(str(x).endswith(':/nsys:ro') for x in docker)==1
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',PORT))
    write(HERE/'pre_admission_CPU.json',dict(passed=True,actual_runtime_kwargs=new_server.config,native_command=native_command,
        Docker_argv=docker,port_bind_close_passed=True,initial_state_sha256=sha(state/'state.json'),
        scope='Actual frozen binding/argv functions with ADK construction mocked; no container or GPU startup. '
            'Serving configuration restores V312 exactly after removing profiler settings and namespaces. '
            'Unchanged prior CPU regressions reused; no repeat of passing numerical/installer tests.'))
    write(HERE/'run_spec.json',spec)
    shutil.copytree(prepared,HERE/'prepared_sources')
    write(HERE/'admission_decision.json',dict(scope=policy,
        decision='One bounded profile of the current36% recipe before more tile variants. Attribute named '
            'projection/attention costs, graph spans and launch gaps over the actual capture window.',
        cost='Exclusive GPUs0–5;24CPU/208GiB queue/188GiB Docker;480warm+120observe;5s capture;1800s total.',
        cheaper_evidence='V261 profiles MTP2 without M32 at lower KV capacity; counters in V312 do not '
            'attribute its current bottleneck. Reuse unchanged profiler/numerical tests. One final closure, '
            'no repeated successful checks or frequent routine polling.',
        limitations='Graph internals remain unlabelled. Profiling and dynamic trajectories prevent causal '
            'speedup claims. Original warmup/context failures remain retained. No quality gate relaxed.'))
    job.update(label='adk-e2b-qat-MTP4-M32-nsys5-20261019-v319',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_mtp4_adk.py'),
            '--spec',str(HERE/'run_spec.json'),'--output','{output}'],decision=policy)
    added=[Path(__file__),*[HERE/n for n in ('run_spec.json','admission_decision.json',
        'pre_admission_CPU.json','compaction_state_initial.json')],PRIOR/'closed_audit.json',
        PRIOR/'per_gpu_work_v314.json',PRIOR/'warmup_context_readout.json',PROFILE/'closed_audit.json',
        PROFILE/'job.json',*[p for p in (HERE/'prepared_sources').rglob('*') if p.is_file()]]
    job['source_sha256'].update({str(p):sha(p) for p in added})
    write(HERE/'job.json',job)
    print(json.dumps(dict(label=job['label'],source_pins=len(job['source_sha256']),CPU_binding_passed=True)))
