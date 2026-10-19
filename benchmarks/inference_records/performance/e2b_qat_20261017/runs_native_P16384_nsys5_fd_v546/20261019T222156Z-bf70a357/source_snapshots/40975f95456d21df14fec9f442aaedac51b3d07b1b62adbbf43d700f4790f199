"""Prepare, but do not enqueue, a current-control five-second CUDA diagnostic."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sys
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/native_P16384_nsys5_fd_v546'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_P16384_nsys5_fd_v546')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    prior = BASE/'preparation/prefill16384_v502_cache'
    old_spec, old_job = read(prior/'run_spec.json'), read(prior/'job.json')
    closed = read(prior/'closed_audit_P16384_v502_cache.json')
    assert closed['valid_short_screen'] and not closed['metrics']['context_failures'] and not closed['metrics']['task_errors']
    old_profile = BASE/'preparation/mtp4_M32_nsys_v319'
    assert read(old_profile/'closed_audit.json')['hardware_artifacts_verified'] == 21
    trace_source = BASE/'preparation/mtp_uni_nsys_v261'
    trace_job = read(trace_source/'job.json')
    PREP.mkdir(); RUNTIME.mkdir(); prepared = RUNTIME/'prepared'; prepared.mkdir()
    for name, digest in old_spec['prepared_sources_sha256'].items():
        source = prior/'prepared_sources'/name; assert sha(source) == digest
        target = prepared/name; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source,target)
    for name in ['nsys_python.py','nsys_config.json']:
        source = trace_source/'prepared_sources'/name
        assert sha(source) == trace_job['source_sha256'][str(source)]
        shutil.copyfile(source,prepared/name)
    (prepared/'nsys_python.py').chmod(0o755)
    assert '--duration=5' in read(prepared/'nsys_config.json')['flags']
    benchmark = prepared/'benchmark.py'; original_source = benchmark.read_text()
    anchor = "'-v', f'{prepared}:/reproduction:ro', '-v', f'{directory}:/kaggle/working',"
    mount = "\n            '-v', '/home/kd/.local/opt/nvidia/nsight-systems/2026.3.2:/nsys:ro',"
    assert original_source.count(anchor) == 1 and '/nsys:ro' not in original_source
    derived = original_source.replace(anchor, anchor+mount)
    assert derived.replace(anchor+mount,anchor) == original_source
    ast.parse(derived); benchmark.write_text(derived)
    original = read(prepared/'run-config.json'); config = deepcopy(original)
    assert original['native_vllm_python'] == '/usr/bin/python3' and original['gpu_memory_utilization'] == .95
    assert '--profiler-config' not in original['vllm_extra_args']
    initial = BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial) == '6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    state = RUNTIME/'compaction_state'; state.mkdir(); shutil.copyfile(initial,state/'state.json')
    config.update(port=21956,compaction_state_dir=str(state),native_vllm_python='/reproduction/nsys_python.py')
    config['vllm_extra_args'] += ['--profiler-config',json.dumps(dict(profiler='cuda'))]
    inverse = deepcopy(config); inverse.update({k:original[k] for k in ['port','compaction_state_dir','native_vllm_python']})
    inverse['vllm_extra_args'] = inverse['vllm_extra_args'][:-2]; assert inverse == original
    (prepared/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    hashes = {name:sha(prepared/name) for name in old_spec['prepared_sources_sha256']}
    assert {name for name in hashes if hashes[name] != old_spec['prepared_sources_sha256'][name]} == {'benchmark.py','run-config.json'}
    hashes.update({name:sha(prepared/name) for name in ['nsys_python.py','nsys_config.json']})
    fake = types.ModuleType('adk_submission'); fake.VllmConfig = lambda **kwargs:kwargs
    class Server:
        def __init__(self,config,**kwargs): self.config=config
        def build_cmd(self): return ['/usr/bin/python3','-m','vllm.entrypoints.openai.api_server']
    fake.VllmServer=Server
    fake.discover_adapters=lambda *a,**k:types.SimpleNamespace(adapters={})
    swe=types.ModuleType('swegemma.config'); swe.ALLOWED_ADAPTER_EXTENSIONS=()
    node=next(n for n in ast.parse((prepared/'runtime.py').read_text()).body
        if isinstance(n,ast.FunctionDef) and n.name=='server_objects')
    namespace=dict(SUBMISSION=Path('/submission'))
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<frozen-server-binding>','exec'),namespace)
    with patch.dict(sys.modules,{'adk_submission':fake,'swegemma.config':swe}):
        old_server,_=namespace['server_objects'](original)
        new_server,_=namespace['server_objects'](config)
    inverse=deepcopy(new_server.config); inverse['extra_args']=inverse['extra_args'][:-2]
    assert inverse == old_server.config
    assert new_server.build_cmd()[0] == '/reproduction/nsys_python.py'
    assert [old_server.build_cmd()[0],*new_server.build_cmd()[1:]] == old_server.build_cmd()
    node=next(n for n in ast.parse(derived).body if isinstance(n,ast.FunctionDef) and n.name=='docker_command')
    namespace=dict(Path=Path,IMAGE=old_spec['image'])
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<frozen-docker-binding>','exec'),namespace)
    docker=namespace['docker_command'](config|dict(submission_dir=str(prepared/'mini-swe-submission')),
        prepared,RUNTIME/'CPU_argv_only','unused-current-control-profile')
    assert docker[docker.index('--cpus')+1]=='26' and docker[docker.index('--memory')+1]=='200g'
    assert sum(str(x).endswith(':/assistant:ro') for x in docker)==1
    assert sum(str(x).endswith(':/nsys:ro') for x in docker)==1
    assert docker[docker.index('--gpus')+1]=='"device=0,1,2,3,4,5"'
    with socket.socket() as probe: probe.bind(('127.0.0.1',21956))
    assert shutil.disk_usage(RUNTIME).free>=64*2**30
    write(PREP/'CPU_preparation.json',dict(passed=True,configuration_exact_inverse=True,
        Docker_bind_exact_inverse=True,unchanged_original_files=len(old_spec['prepared_sources_sha256'])-2,
        actual_mocked_native_command=new_server.build_cmd(),Docker_argv=docker,
        original_profiler_sources_reused=True,initial_state_sha256=sha(initial),
        scope='Actual frozen binding functions with ADK construction mocked. No container/model/GPU '
            'startup. Reuse unchanged supervised-profiler and numerical checks; no arithmetic changes.'))
    policy=('Diagnostic of audited P16384 control with QAT/BF16/MTP4 standard verifier/M32/local2D/'
        'guardedq5, DP6/API6/B128/TP1/PP1/.95KV/context32768, setup16/26CPU/200GiB Docker and '
        'exact14K initial state; all original tasks/tools/sampling/stopping/caps. Only existing '
        'supervised5s process-tree CUDA/graph trace, read-only Nsight mount, native CUDA profiler '
        'flag, host4096FD admission and fresh namespaces differ. No GPU6 or arithmetic change. '
        'Trace overhead remains included; no performance/quality promotion or equivalence claim.')
    decision=('Prepared fallback only. Enqueue only if the clean memory98/FD and graph640/FD '
        'screens do not supply a valid >50% candidate and no newer current-control trace exists. '
        'The latest audited control is45.18-45.64%; rejectedP32768 reproduces5090partial44-46% '
        'versus4090partial54%. Earlier MTP4 trace usedP8192/setup8/24CPU/188GiB and18.99% '
        'some-I/O pressure; current control usesP16384/setup16/26CPU/200GiB and4.56%. '
        'Historical kernel/launch shares cannot identify current recoverable time. One5second '
        'trace can locate current named-kernel, graph and launch gaps before another kernel change.')
    limits=('ExclusiveGPUs0-5,26CPU/208GiB queue/200GiB Docker,1800seconds total,480warmup/'
        '120observation with5second capture at warmup+45. Original context/error/preemption/work/'
        'source/seed/retention guards remain; graph internals unlabelled. No600second/all-ten-minute '
        '>50%, full32K occupancy or zero-loss quality qualification. Raw traces remain on Alex.')
    spec=deepcopy(old_spec); spec.update(prepared=str(prepared),prepared_sources_sha256=hashes,
        records=str(BASE/'runs_native_P16384_nsys5_fd_v546'),kernel_profile=True,user_policy=policy+limits)
    write(PREP/'run_spec.json',spec); write(PREP/'contract.json',dict(policy=policy,decision=decision,cost_and_limits=limits))
    (PREP/'README.md').write_text('# Prepared current-control five-second CUDA diagnostic\n\n'+decision+'\n\n'+policy+'\n\n'+limits+'\n')
    shutil.copytree(prepared,PREP/'prepared_sources')
    (PREP/'.gitignore').write_text('# Retain this exact small frozen agent source archive.\n!prepared_sources/submission.zip\n')
    fd=BASE/'preparation/native_prefill32768_mem98_fd_v541'
    sources=[Path(__file__),*[p for p in PREP.rglob('*') if p.is_file()],
        ROOT/'benchmarks/training_perf/inference_adk_qat_fd_run.py',
        ROOT/'benchmarks/training_perf/test_inference_adk_qat_fd_run.py',fd/'CPU_receipt.json',
        prior/'closed_audit_P16384_v502_cache.json',prior/'per_gpu_work_P16384_v502_cache.json',
        old_profile/'closed_audit.json',old_profile/'pre_admission_CPU.json',old_profile/'nsys_gap_readout.json',
        trace_source/'job.json',ROOT/'benchmarks/training_perf/inference_adk_qat_nsys_gaps.py']
    job=deepcopy(old_job);job.update(label='adk-e2b-qat-native-P16384-nsys5-fd4096-20261019-v546',kind='diagnostic',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_fd_run.py'),
            '--spec',str(PREP/'run_spec.json'),'--output','{output}'],
        source_sha256={**old_job['source_sha256'],**{str(p):sha(p) for p in sources}},decision=decision+policy+limits)
    write(PREP/'job.json',job)
    print(json.dumps(dict(prepared=True,source_pins=len(job['source_sha256']),
        exact_inverse=True,CPU_binding_passed=True,GPU_enqueued=False)))
