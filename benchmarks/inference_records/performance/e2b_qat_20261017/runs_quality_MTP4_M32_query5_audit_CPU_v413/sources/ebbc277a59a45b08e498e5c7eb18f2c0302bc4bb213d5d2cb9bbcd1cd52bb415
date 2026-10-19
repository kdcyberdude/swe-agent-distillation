"""Freeze one bounded joint MTP4/M32 ADK screen after both real witnesses."""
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
CONTROL = HERE.parent/'mtp4_mem95_uni_w480_m120_v291'
JOINT = HERE.parent/'mtp4_M32_joint_v301'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_mtp4_M32_mem95_state15_v312')
PORT = 21112


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')


if __name__ == '__main__':
    job = read(CONTROL/'job.json')
    assert all(sha(Path(p))==digest for p,digest in job['source_sha256'].items())
    queue = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/job['label']
    receipt,measurement = read(queue/'receipt.json'),read(queue/'worker/measurement.json')
    assert receipt['exit_code']==0 and not receipt['timed_out']
    assert measurement['step_work']['valid'] and measurement['step_work']['invalid_requests']==0
    assert measurement['observed_context_failures']==measurement['observed_task_errors']==1
    completion = BASE/'runs_MTP4_mem95_closure_CPU_v292/retention_completion_v305.json'
    assert read(completion)['completed_math_reports_rechecked']
    joint = read(JOINT/'closed_audit_v310.json')
    assert joint['joint_MTP4_M32_witness_passed'] and len(joint['per_architecture'])==2
    proofs = [JOINT/'closed_audit_v310.json',completion,CONTROL/'closed_audit.json',
        CONTROL/'per_gpu_work_v293.json']
    for arch in ('sm120','sm89'):
        manifest = read(JOINT/f'{arch}_job_v309.json')
        assert all(sha(Path(p))==digest for p,digest in manifest['source_sha256'].items())
        job['source_sha256'].update(manifest['source_sha256'])
        for path,digest in read(JOINT/f'{arch}_spec_v309.json')['source_sha256'].items():
            assert sha(Path(path))==digest
        for kind,version in (('mixed',167),('native',181)):
            proof = BASE/f'runs_prefill_{kind}_{arch}_v{version}/closed_audit.json'
            assert read(proof)['passed']
            proofs.append(proof)
    prior_run = Path(read(queue/'worker/campaign_location.json')['directory'])
    prior_record = BASE/'runs_mtp4_mem95_uni_v291'/prior_run.name
    learned = Path(read(CONTROL/'run_spec.json')['prepared']).parent/'compaction_state/state.json'
    assert sha(learned)==sha(prior_record/'compaction_state.json')
    assert read(learned)['threshold']==15000 and read(learned)['backoffs']==9
    original = read(CONTROL/'prepared_sources/run-config.json')
    assert original['gpu_memory_utilization']==.95
    RUNTIME.mkdir(exist_ok=False)
    prepared = RUNTIME/'prepared'
    shutil.copytree(CONTROL/'prepared_sources',prepared)
    state = RUNTIME/'compaction_state'
    state.mkdir()
    for target in (state/'state.json',HERE/'compaction_state_initial.json'):
        shutil.copyfile(learned,target)
        assert sha(target)==sha(learned)
    config = copy.deepcopy(original)
    config.update(port=PORT,compaction_state_dir=str(state))
    index = config['vllm_extra_args'].index('--worker-extension-cls')+1
    assert config['vllm_extra_args'][index]=='inference_adk_qat_mtp_worker.MtpWorkerExtension'
    config['vllm_extra_args'][index]='inference_adk_qat_mtp_prefill_worker.MtpPrefillWorkerExtension'
    restored = copy.deepcopy(config)
    restored['vllm_extra_args'][index]=original['vllm_extra_args'][index]
    for name in ('port','compaction_state_dir'):
        restored[name]=original[name]
    assert restored==original
    (prepared/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    spec = read(CONTROL/'run_spec.json')
    for name in ('inference_adk_qat_prefill_reuse.py','inference_adk_qat_prefill_policy.py',
            'inference_adk_qat_prefill_worker.py','inference_adk_qat_mtp_prefill_worker.py'):
        source = ROOT/'benchmarks/training_perf'/name
        shutil.copyfile(source,prepared/name)
        spec['prepared_sources_sha256'][name]=sha(source)
    spec.update(prepared=str(prepared),records=str(BASE/'runs_mtp4_M32_mem95_state15_v312'))
    spec['prepared_sources_sha256']['run-config.json']=sha(prepared/'run-config.json')
    spec['joint_MTP4_M32_witness']=str(JOINT/'closed_audit_v310.json')
    spec['joint_MTP4_M32_witness_sha256']=sha(JOINT/'closed_audit_v310.json')
    policy = ('Original V291 QAT/BF16 target, verified BF16 assistant, native MTP4/standard/V2/uni/async, '
        'local2D,DP6/API6/B128/P8192/setup8/.95KV and32K actor tasks/tools/sampling/accounting. '
        'Change worker to the jointly witnessed MTP4/M32 composition, copy the byte-exact learned15K '
        'adaptive-compaction state from closed V291, and use fresh port/state/records namespaces. '
        'Global512/8Q/1KV BF16 prefill uses the unchanged operation-qualified M32 helper only when '
        'max_query>=64; local and short/decode paths stay native. No profiling.480s warmup+120s measurement, '
        '24CPU/188GiB Docker/208GiB queue/1800s whole-job, exclusive GPUs0–5, no GPU6. '
        'All proposal/rejection/verification/tool/grading/synchronization costs remain in wall time/energy. '
        'Require original valid ledger, six actual M32 startup guards, native MTP counters, independent '
        'closed/per-GPU audit and full attempt retention. Two inputs differ from V291; no causal M32 '
        'speedup, task accuracy, sustained600s/all-ten-minute or >50% qualification from this short screen. '
        'Original zero-loss paired-quality and numerical gates remain unchanged.')
    spec['user_policy']=policy
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    from inference_adk_qat_mtp_adk import validate_inputs
    validate_inputs(spec,draft_tokens=4)
    # Use the actual frozen runtime/benchmark functions, with construction stubbed.
    module = types.ModuleType('adk_submission')
    module.VllmConfig = lambda **kwargs:kwargs
    class Server:
        def __init__(self,config,**kwargs):
            self.config=config
    module.VllmServer=Server
    module.discover_adapters=lambda *args,**kwargs:types.SimpleNamespace(adapters={})
    swe=types.ModuleType('swegemma.config');swe.ALLOWED_ADAPTER_EXTENSIONS=()
    tree=ast.parse((prepared/'runtime.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='server_objects')
    namespace=dict(SUBMISSION=Path('/submission'))
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(prepared/'runtime.py'),'exec'),namespace)
    with patch.dict(sys.modules,{'adk_submission':module,'swegemma.config':swe}):
        old,_=namespace['server_objects'](original)
        new,_=namespace['server_objects'](config)
    inverse=copy.deepcopy(new.config)
    old_args,new_args=old.config['extra_args'],inverse['extra_args']
    new_args[new_args.index('--worker-extension-cls')+1]=old_args[old_args.index('--worker-extension-cls')+1]
    inverse['port']=old.config['port']
    assert inverse==old.config
    tree=ast.parse((prepared/'benchmark.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='docker_command')
    namespace=dict(Path=Path,IMAGE=spec['image'])
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(prepared/'benchmark.py'),'exec'),namespace)
    docker=namespace['docker_command'](config|dict(submission_dir=str(prepared/'mini-swe-submission')),
        prepared,RUNTIME/'CPU_argv_only','unused-mtp4-M32-probe')
    assert docker[docker.index('--cpus')+1]=='24' and docker[docker.index('--memory')+1]=='188g'
    assert docker[docker.index('--gpus')+1]=='"device=0,1,2,3,4,5"'
    assert sum(str(x).endswith(':/assistant:ro') for x in docker)==1
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',PORT))
    write(HERE/'pre_admission_CPU.json',dict(passed=True,config_identity_except_extension_namespace=True,
        actual_runtime_kwargs=new.config,Docker_argv=docker,port_bind_close_passed=True,port=PORT,
        learned_state_source=str(learned),learned_state_sha256=sha(learned),
        learned_state=read(learned),joint_witness_passed=True,
        scope='Actual frozen binding/argv functions, ADK construction mocked. No container or GPU/model startup. Learned adaptive state copied byte-exact, not manually edited. Two candidate inputs differ; dynamic trajectories do not establish causal M32 speedup.'))
    write(HERE/'run_spec.json',spec)
    shutil.copytree(prepared,HERE/'prepared_sources')
    write(HERE/'admission_decision.json',dict(scope=policy,
        decision='Run one bounded joint candidate screen after both real eager MTP4/M32 witnesses pass all five emitted-ID/stop pairs and independent10-response work accounting.',
        cost='Exclusive physical GPUs0–5,24CPU/208GiB queue/188GiB Docker,480warm+120measure,1800s whole-job.',
        cheaper_evidence='Existing FP64 operation proofs and fresh joint native witnesses preserve their fixed gates. They cannot establish full-graph/DP6 loaded behavior, context cleanliness, preemptions, useful MFU, power or bandwidth. No serving promotion from witnesses.',
        quality='Original zero-loss paired task-quality and fixed numerical gates remain unchanged; no task-accuracy qualification from this screen.'))
    job.update(label='adk-e2b-qat-MTP4-M32-mem95-state15-uni-w480-m120-20261018-v312',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_mtp4_adk.py'),
            '--spec',str(HERE/'run_spec.json'),'--output','{output}'],decision=policy)
    added=[Path(__file__),HERE/'run_spec.json',HERE/'admission_decision.json',
        HERE/'pre_admission_CPU.json',HERE/'compaction_state_initial.json',*proofs,
        *[p for p in (HERE/'prepared_sources').rglob('*') if p.is_file()]]
    job['source_sha256'].update({str(p):sha(p) for p in added})
    assert all(Path(p).is_relative_to(ROOT) and sha(Path(p))==d for p,d in job['source_sha256'].items())
    write(HERE/'job.json',job)
    print(json.dumps(dict(label=job['label'],source_pins=len(job['source_sha256']),CPU_binding_passed=True)))
