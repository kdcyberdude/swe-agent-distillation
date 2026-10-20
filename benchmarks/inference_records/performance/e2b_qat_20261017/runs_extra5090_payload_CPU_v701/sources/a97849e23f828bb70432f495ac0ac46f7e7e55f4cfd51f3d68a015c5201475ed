"""Prepare one native graph/KV combination against the audited watermark control."""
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
PREP = BASE/'preparation/native_prefill32768_graph640_mem97_wm3_fd_v583'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_prefill32768_graph640_mem97_wm3_fd_v583')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    prior = BASE/'preparation/native_prefill32768_wm3_fd_v502_cache'
    old_spec, old_job = read(prior/'run_spec.json'), read(prior/'job.json')
    closed = read(prior/'closed_audit_wm3_v502_cache.json')
    assert closed['valid_short_screen'] and closed['actual_native_token_budget'] == 32768
    assert not any(closed['campaign_preemptions_by_rank'].values())
    assert closed['metrics']['observed_step_MFU_pct_lower'] < 50
    assert read(prior/'per_gpu_work_wm3_v502_cache.json')['passed']
    for path, expected in old_job['source_sha256'].items():
        assert sha(path) == expected, path
    graph_prep = BASE/'preparation/graph640_v502_cache'
    coverage = read(graph_prep/'coverage_evidence.json')
    graph_proof = read(graph_prep/'CPU_preparation.json')
    compilation = graph_proof['compilation_config']
    assert coverage['passed'] and coverage['maximum_captured_tokens'] == 512
    assert graph_proof['passed'] and len(coverage['captured_sizes']) == 57
    assert compilation == dict(cudagraph_capture_sizes=coverage['captured_sizes']+[640],
        max_cudagraph_capture_size=640)
    descriptor = read(BASE/'preparation/graph_descriptor_v502_cache/descriptor_readout.json')
    assert descriptor['passed']
    memory_prep = BASE/'preparation/native_prefill32768_mem97_fd_v550'
    memory_proof = read(memory_prep/'CPU_preparation.json')
    memory_closed = read(memory_prep/'closed_rejection_v560.json')
    assert memory_proof['passed'] and memory_proof['native_startup_guard_preserved']
    assert memory_closed['actual_memory_fraction'] == .97
    assert len(memory_closed['native_graph_memory_profiling_headers']) == 6
    assert memory_closed['qualification_rejected']
    fd = BASE/'preparation/native_prefill32768_mem98_fd_v541/CPU_receipt.json'
    fd_proof = read(fd)
    wrapper = ROOT/'benchmarks/training_perf/inference_adk_qat_fd_run.py'
    tests = ROOT/'benchmarks/training_perf/test_inference_adk_qat_fd_run.py'
    assert fd_proof['exit_code'] == 0 and sha(wrapper) == fd_proof['wrapper_sha256']
    assert sha(tests) == fd_proof['tests_sha256']
    PREP.mkdir(); RUNTIME.mkdir(); prepared = RUNTIME/'prepared'; prepared.mkdir()
    for name, expected in old_spec['prepared_sources_sha256'].items():
        source = prior/'prepared_sources'/name
        assert sha(source) == expected, name
        target = prepared/name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    original = read(prepared/'run-config.json'); config = deepcopy(original)
    flags = config['vllm_extra_args']
    assert flags.count('--watermark') == 1 and flags[flags.index('--watermark')+1] == '0.03'
    assert '--compilation-config' not in flags and '--profiler-config' not in flags
    assert flags[flags.index('--max-num-batched-tokens')+1] == '32768'
    assert original['gpu_memory_utilization'] == .95
    initial = BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial) == '6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    state = RUNTIME/'compaction_state'; state.mkdir(); shutil.copyfile(initial, state/'state.json')
    flags.extend(['--compilation-config', json.dumps(compilation)])
    config.update(gpu_memory_utilization=.97, port=22410, compaction_state_dir=str(state))
    inverse = deepcopy(config); del inverse['vllm_extra_args'][-2:]
    inverse.update({key:original[key] for key in ('gpu_memory_utilization','port','compaction_state_dir')})
    assert inverse == original
    (prepared/'run-config.json').write_text(json.dumps(config, indent=2)+'\n')
    hashes = {name:sha(prepared/name) for name in old_spec['prepared_sources_sha256']}
    assert {name for name in hashes if hashes[name] != old_spec['prepared_sources_sha256'][name]} == {'run-config.json'}
    for path in prepared.rglob('*.py'):
        ast.parse(path.read_text())
    fake = types.ModuleType('adk_submission'); fake.VllmConfig = lambda **kwargs:kwargs
    class Server:
        def __init__(self, config, **kwargs): self.config = config
        def build_cmd(self): return ['/usr/bin/python3','-m','vllm.entrypoints.openai.api_server']
    fake.VllmServer = Server
    fake.discover_adapters = lambda *a,**k:types.SimpleNamespace(adapters={})
    swe = types.ModuleType('swegemma.config'); swe.ALLOWED_ADAPTER_EXTENSIONS = ()
    node = next(node for node in ast.parse((prepared/'runtime.py').read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == 'server_objects')
    namespace = dict(SUBMISSION=Path('/submission'))
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<frozen-server-binding>', 'exec'), namespace)
    with patch.dict(sys.modules, {'adk_submission':fake,'swegemma.config':swe}):
        old_server,_ = namespace['server_objects'](original)
        new_server,_ = namespace['server_objects'](config)
    bound = deepcopy(new_server.config)
    assert json.loads(bound['extra_args'][-1]) == compilation
    assert bound['extra_args'][-2] == '--compilation-config'
    del bound['extra_args'][-2:]
    assert bound['gpu_memory_utilization'] == .97
    bound['gpu_memory_utilization'] = .95
    assert bound == old_server.config
    probes = []
    try:
        for port in range(22410, 22416):
            probe = socket.socket(); probe.bind(('127.0.0.1', port)); probes.append(probe)
    finally:
        for probe in probes: probe.close()
    assert shutil.disk_usage(RUNTIME).free >= 64*2**30
    shutil.copytree(prepared, PREP/'prepared_sources')
    (PREP/'.gitignore').write_text('# Retain exact small frozen actor source archive.\n!prepared_sources/submission.zip\n')
    policy = ('Native P32768/QAT/BF16/MTP4 standard verifier/M32/local2D/guardedq5, '
        'TP1/PP1/DP6/API6/B128/768actor lanes/setup16/26CPU/200GiB Docker/4096FD and32K ceiling. '
        'All34 executable/helper files and original14Kinitial state remain byte exact. '
        'Keep native watermark0.03; add exactly graph640 to all57 existing sizes and raise '
        'native memory fraction0.95to0.97, plus fresh namespaces. All native startup, graph '
        'memory profiling, preemption/work/context/error/numerical/quality/retention guards remain.')
    decision = ('Audited P32768/.95/watermark.03 measures46.60-46.97% useful MFU with zero '
        'campaign preemptions/context/task failures. Its4090ranks reach51-55%, while5090ranks '
        'reach41-42% on different dynamic request histories. Prior source-verified coverage '
        'finds many5090no-prefill steps above512; native MTP4 can require128*5=640tokens. '
        'Graph640 alone and memory97 alone had invalid KV ledgers without admission reserve. '
        'Test their single combined native configuration with the now audited3%reserve. '
        'Native97startup passed all six cards previously; this is not a future memory guarantee. '
        'Extra graph storage/padding and duplicated prefill may outweigh replay gains. '
        'This tests the combination, not individual causal contributions. Reject any invalid '
        'work or campaign preemption/context/task error. No automatic sweep or service termination.')
    limits = ('One exclusiveGPUs0-5 screen,26CPU/208GiB queue/200GiB Docker/1800s outer, '
        '480warmup/120measured,64GiBstartup/16GiBruntime disk guards. GPU6excluded. '
        'Track useful MFU, prefill, sampled and completed generation, power/energy, DRAM/PCIe '
        'over the same120s window; retain all attempts and failures. No padding/recomputation '
        'credit, uniformfull32K, sustained600s/alltenwindows, zero-loss task quality or '
        'equivalent-quality whole-job time/energy claim.')
    write(PREP/'contract.json', dict(policy=policy, decision=decision, cost_and_limits=limits))
    write(PREP/'CPU_preparation.json', dict(passed=True, configuration_exact_inverse=True,
        unchanged_executable_helper_files=len(hashes)-1, initial_state_sha256=sha(initial),
        compilation_config=compilation, frozen_server_binding_forwarding_passed=True,
        external_ADK_construction_mocked=True, descriptor_proof_reused=True,
        native_startup_guard_preserved=True, prior_actual97startup_six_headers_verified=True,
        original_observer_class_preserved=True,
        scope='CPU configuration/source/native-binding proof only. Existing graph/allocator/FD CPU checks reused; actual runtime headers, original work validity and full strict closure remain required.'))
    spec = deepcopy(old_spec); spec.update(prepared=str(prepared), prepared_sources_sha256=hashes,
        records=str(BASE/'runs_native_prefill32768_graph640_mem97_wm3_fd_v583'), user_policy=policy+limits)
    write(PREP/'run_spec.json', spec)
    (PREP/'README.md').write_text('# Native graph640,97%memory and3%reserve at P32768\n\n'+decision+'\n\n'+policy+'\n\n'+limits+'\n')
    sources = [Path(__file__), wrapper, tests, fd, prior/'closed_audit_wm3_v502_cache.json',
        prior/'per_gpu_work_wm3_v502_cache.json', graph_prep/'coverage_evidence.json',
        graph_prep/'CPU_preparation.json', memory_prep/'CPU_preparation.json',
        memory_prep/'closed_rejection_v560.json',
        BASE/'preparation/graph_descriptor_v502_cache/descriptor_readout.json',
        ROOT/'benchmarks/training_perf/inference_adk_native_graph_config.py',
        ROOT/'benchmarks/training_perf/test_inference_adk_native_graph_config.py']
    sources += [path for path in PREP.rglob('*') if path.is_file()]
    job = deepcopy(old_job); job.update(label='adk-e2b-qat-native-P32768-CG640-mem97-wm3-20261020-v583',
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(wrapper), '--spec', str(PREP/'run_spec.json'), '--output','{output}'],
        source_sha256={**old_job['source_sha256'], **{str(path):sha(path) for path in sources}},
        decision=decision+policy+limits)
    write(PREP/'job.json', job)
    print(json.dumps(dict(prepared=True, source_pins=len(job['source_sha256']),
        unchanged_executable_helper_files=len(hashes)-1, exact_inverse=True, GPU_enqueued=False)))
