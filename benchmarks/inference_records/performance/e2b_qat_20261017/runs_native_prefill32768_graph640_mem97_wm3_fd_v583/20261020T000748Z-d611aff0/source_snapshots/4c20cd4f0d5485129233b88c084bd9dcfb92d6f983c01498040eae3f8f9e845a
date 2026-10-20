"""Prepare one native admission-headroom screen with unchanged inference code."""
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
PREP = BASE/'preparation/native_prefill32768_wm3_fd_v502_cache'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_prefill32768_wm3_fd_v502_cache')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')


if __name__ == '__main__':
    prior = BASE/'preparation/native_prefill32768_v527'
    old_spec, old_job = read(prior/'run_spec.json'), read(prior/'job.json')
    for path, expected in old_job['source_sha256'].items():
        assert sha(path) == expected, path
    admission = BASE/'preparation/native_admission_v502_cache'
    proof = read(admission/'CPU_admission_proof.json')
    assert proof['passed'] and len(proof['symbolic_allocator_cases']) == 9
    for path, expected in proof['source_sha256'].items():
        assert sha(path) == expected, path
    assert proof['native_watermark_CLI'] == '--watermark'
    assert proof['native_defaults'] == dict(scheduler_reserve_full_isl=True,watermark=0.0)
    fd = BASE/'preparation/native_prefill32768_mem98_fd_v541/CPU_receipt.json'
    descriptor = read(fd)
    wrapper = ROOT/'benchmarks/training_perf/inference_adk_qat_fd_run.py'
    tests = ROOT/'benchmarks/training_perf/test_inference_adk_qat_fd_run.py'
    assert descriptor['exit_code'] == 0 and sha(wrapper) == descriptor['wrapper_sha256']
    assert sha(tests) == descriptor['tests_sha256']
    PREP.mkdir(); RUNTIME.mkdir(); prepared = RUNTIME/'prepared'; prepared.mkdir()
    for name, expected in old_spec['prepared_sources_sha256'].items():
        source = prior/'prepared_sources'/name
        assert sha(source) == expected
        target = prepared/name; target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
    original = read(prepared/'run-config.json'); config = deepcopy(original)
    flags = config['vllm_extra_args']
    assert '--watermark' not in flags and '--profiler-config' not in flags
    assert flags[flags.index('--max-num-batched-tokens')+1] == '32768'
    assert flags[flags.index('--scheduler-cls')+1] == 'inference_adk_qat_mtp_scheduler.Mtp4ObservedScheduler'
    assert original['gpu_memory_utilization'] == .95
    initial = BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial) == '6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    state = RUNTIME/'compaction_state'; state.mkdir(); shutil.copyfile(initial,state/'state.json')
    flags += ['--watermark','0.03']
    config.update(port=22312,compaction_state_dir=str(state))
    inverse = deepcopy(config); inverse['vllm_extra_args'] = inverse['vllm_extra_args'][:-2]
    inverse.update({key:original[key] for key in ('port','compaction_state_dir')})
    assert inverse == original
    (prepared/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    hashes = {name:sha(prepared/name) for name in old_spec['prepared_sources_sha256']}
    assert {name for name in hashes if hashes[name] != old_spec['prepared_sources_sha256'][name]} == {'run-config.json'}
    # Execute the frozen server binding with only external ADK construction mocked.
    fake = types.ModuleType('adk_submission'); fake.VllmConfig = lambda **kwargs:kwargs
    class Server:
        def __init__(self,config,**kwargs): self.config = config
        def build_cmd(self): return ['/usr/bin/python3','-m','vllm.entrypoints.openai.api_server']
    fake.VllmServer = Server
    fake.discover_adapters = lambda *a,**k:types.SimpleNamespace(adapters={})
    swe = types.ModuleType('swegemma.config'); swe.ALLOWED_ADAPTER_EXTENSIONS = ()
    node = next(node for node in ast.parse((prepared/'runtime.py').read_text()).body
        if isinstance(node,ast.FunctionDef) and node.name == 'server_objects')
    namespace = dict(SUBMISSION=Path('/submission'))
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<frozen-server-binding>','exec'),namespace)
    with patch.dict(sys.modules,{'adk_submission':fake,'swegemma.config':swe}):
        old_server,_ = namespace['server_objects'](original)
        new_server,_ = namespace['server_objects'](config)
    bound = deepcopy(new_server.config)
    assert bound['extra_args'][-2:] == ['--watermark','0.03']
    bound['extra_args'] = bound['extra_args'][:-2]
    assert bound == old_server.config
    probes = []
    try:
        for port in range(22312,22318):
            probe = socket.socket(); probe.bind(('127.0.0.1',port)); probes.append(probe)
    finally:
        for probe in probes: probe.close()
    assert shutil.disk_usage(RUNTIME).free >= 64*2**30
    shutil.copytree(prepared,PREP/'prepared_sources')
    (PREP/'.gitignore').write_text('# Exact small frozen actor source archive.\n!prepared_sources/submission.zip\n')
    policy = ('Native P32768/.95KV/QAT/BF16/MTP4 standard verifier/M32/local2D/guardedq5, '
        'TP1/PP1/DP6/API6/B128/768actor lanes/setup16/26CPU/200GiB Docker and32K ceiling. '
        'All34 executable/helper files, original qualified observer class and canonical14K '
        'initial state remain byte exact. Add only native --watermark0.03, the already qualified '
        'host4096FD admission wrapper and fresh namespaces. No model, arithmetic, sampling, '
        'stopping, task, quality tolerance or memory/preemption/work guard change.')
    decision = ('The unqualified nativeP32768screen has7preemptions and149invalid observations; '
        'memory97still has measured preemptions on4090ranks2/3. Current-control trace closure '
        'is valid with5.2-8.3% submission-late spans and dominant projection/attention operators. '
        'Test whether native admission headroom can retain larger-prefill useful work without '
        'over-admitting new requests. Three percent is a predeclared bounded headroom trial, '
        'not a proven safe or optimal value. Nine exact native CPU allocator cases establish '
        'the branch semantics; running requests can still consume headroom. Reject any invalid '
        'work/context/task/preemption outcome. No automatic sweep, GPU6 or service termination.')
    limits = ('One exclusiveGPUs0-5 screen,26CPU/208GiB queue/200GiB Docker,1800s outer, '
        '480s warmup/120s measured and original64/16GiBdisk guards. Track MFU,prefill/generation, '
        'power/energy,DRAM/PCIe,KV/request counters and retained attempts. No600s/all-ten-minute '
        '>50%, useful uniformfull32K, quality or equivalent-quality job-cost qualification.')
    write(PREP/'contract.json',dict(policy=policy,decision=decision,cost_and_limits=limits))
    write(PREP/'CPU_preparation.json',dict(passed=True,configuration_exact_inverse=True,
        unchanged_executable_helper_files=len(hashes)-1,initial_state_sha256=sha(initial),
        frozen_server_binding_forwarding_passed=True,external_ADK_construction_mocked=True,
        native_allocator_cases_reused=9,admission_proof_sha256=sha(admission/'CPU_admission_proof.json'),
        original_observer_class_preserved=True,descriptor_receipt_sha256=sha(fd),
        scope='CPU source/config/binding and existing descriptor checks; no model/GPU or actual native runtime watermark readback. Actual native CLI/counters and strict work closure remain required.'))
    spec = deepcopy(old_spec); spec.update(prepared=str(prepared),prepared_sources_sha256=hashes,
        records=str(BASE/'runs_native_prefill32768_wm3_fd_v502_cache'),user_policy=policy+limits)
    write(PREP/'run_spec.json',spec)
    (PREP/'README.md').write_text('# Native3% admission headroom at P32768\n\n'+decision+'\n\n'+policy+'\n\n'+limits+'\n')
    sources = [Path(__file__),wrapper,tests,fd,admission/'CPU_admission_proof.json',
        BASE/'preparation/audit_native_admission_v502_cache.py',
        admission/'config/scheduler.py',admission/'engine/arg_utils.py',
        BASE/'preparation/native_KV_pool_v555/kv_cache_manager.py',
        BASE/'preparation/native_KV_pool_v555/scheduler.py',
        BASE/'preparation/native_P16384_nsys5_fd_v546/closed_diagnostic_v546.json',
        BASE/'preparation/graph640_fd4096_v502_cache/closed_rejection_graph640_fd4096_v502_cache.json']
    sources += [path for path in PREP.rglob('*') if path.is_file()]
    job = deepcopy(old_job); job.update(label='adk-e2b-qat-native-P32768-wm3-fd4096-20261019-v502-cache',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(wrapper),'--spec',str(PREP/'run_spec.json'),'--output','{output}'],
        source_sha256={**old_job['source_sha256'],**{str(path):sha(path) for path in sources}},
        decision=decision+policy+limits)
    write(PREP/'job.json',job)
    print(json.dumps(dict(prepared=True,source_pins=len(job['source_sha256']),
        unchanged_executable_helper_files=len(hashes)-1,exact_inverse=True,GPU_enqueued=False)))
