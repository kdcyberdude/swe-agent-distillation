"""Prepare one native graph-bucket screen from the independently closed MTP2 control."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import socket
import sys
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
CODE = ROOT / 'benchmarks/training_perf'
PRIOR = BASE / 'preparation/native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'
PREP = BASE / 'preparation/native_MTP2_densegraphs_P32768_mem97_wm3_fd_v502_cache'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_MTP2_densegraphs_P32768_mem97_wm3_fd_v502_cache')
sys.path.insert(0, str(CODE))
from gpu_queue import validate
from inference_adk_qat_mtp_adk import validate_inputs
from inference_adk_qat_mtp2_fd_adk import validate_joint


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    text = json.dumps(value, indent=2) + '\n'
    if path.exists():
        assert path.read_text() == text, path
    else:
        with path.open('x') as stream:
            stream.write(text)


if __name__ == '__main__':
    old_spec, old_job = read(PRIOR / 'run_spec.json'), read(PRIOR / 'job.json')
    closed = read(PRIOR / 'closed_audit_v502_cache.json')
    assert closed['valid_short_screen'] and not any(closed['campaign_preemptions_by_rank'].values())
    assert not closed['full_campaign_context_failures'] and not closed['metrics']['campaign_task_errors']
    for path, digest in old_job['source_sha256'].items():
        assert sha(path) == digest, path
    descriptor_path = BASE / 'preparation/MTP2_dense_descriptors_v502_cache/descriptor_readout.json'
    descriptor = read(descriptor_path)
    assert descriptor['passed'] and descriptor['native_decode_query_len'] == 3
    assert descriptor['original_fallback_guards_passed']
    assert descriptor['control_config'] == read(PRIOR / 'CPU_preparation.json')['compilation_config']
    PREP.mkdir(exist_ok=True)
    RUNTIME.mkdir(exist_ok=True)
    prepared = RUNTIME / 'prepared'
    prepared.mkdir(exist_ok=True)
    for name, digest in old_spec['prepared_sources_sha256'].items():
        source = PRIOR / 'prepared_sources' / name
        assert sha(source) == digest
        if name == 'run-config.json':
            continue
        target = prepared / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert sha(target) == digest, target
        else:
            shutil.copyfile(source, target)
    original = read(PRIOR / 'prepared_sources/run-config.json')
    config = deepcopy(original)
    flags = config['vllm_extra_args']
    position = flags.index('--compilation-config') + 1
    assert json.loads(flags[position]) == descriptor['control_config']
    compilation = descriptor['proposed_config']
    assert compilation['max_cudagraph_capture_size'] == 640
    assert set(descriptor['control_config']['cudagraph_capture_sizes']) <= set(compilation['cudagraph_capture_sizes'])
    flags[position] = json.dumps(compilation)
    initial = BASE / 'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial) == '6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    state = RUNTIME / 'compaction_state'
    state.mkdir(exist_ok=True)
    if (state / 'state.json').exists():
        assert sha(state / 'state.json') == sha(initial)
    else:
        shutil.copyfile(initial, state / 'state.json')
    config.update(port=22640, compaction_state_dir=str(state))
    inverse = deepcopy(config)
    inverse['vllm_extra_args'][position] = original['vllm_extra_args'][position]
    inverse.update({key: original[key] for key in ('port', 'compaction_state_dir')})
    assert inverse == original
    write(prepared / 'run-config.json', config)
    hashes = {name: sha(prepared / name) for name in old_spec['prepared_sources_sha256']}
    assert {name for name in hashes if hashes[name] != old_spec['prepared_sources_sha256'][name]} == {'run-config.json'}
    if (PREP / 'prepared_sources').exists():
        assert all(sha(PREP / 'prepared_sources' / name) == digest for name, digest in hashes.items())
    else:
        shutil.copytree(prepared, PREP / 'prepared_sources')
    spec = deepcopy(old_spec)
    spec.update(prepared=str(prepared), prepared_sources_sha256=hashes,
                records=str(BASE / 'runs_native_MTP2_densegraphs_P32768_mem97_wm3_fd_v502_cache'))
    validate_inputs(spec, draft_tokens=2)
    validate_joint(spec)
    fake = types.ModuleType('adk_submission')
    fake.VllmConfig = lambda **kwargs: kwargs
    class Server:
        def __init__(self, config, **kwargs): self.config = config
        def build_cmd(self): return ['/usr/bin/python3', '-m', 'vllm.entrypoints.openai.api_server']
    fake.VllmServer = Server
    fake.discover_adapters = lambda *args, **kwargs: types.SimpleNamespace(adapters={})
    swe = types.ModuleType('swegemma.config')
    swe.ALLOWED_ADAPTER_EXTENSIONS = ()
    node = next(n for n in ast.parse((prepared / 'runtime.py').read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == 'server_objects')
    namespace = dict(SUBMISSION=Path('/submission'))
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<actual-frozen-server-binding>', 'exec'), namespace)
    with patch.dict(sys.modules, {'adk_submission': fake, 'swegemma.config': swe}):
        old_server, _ = namespace['server_objects'](original)
        new_server, _ = namespace['server_objects'](config)
    bound = deepcopy(new_server.config)
    actual_flags = bound['extra_args']
    assert json.loads(actual_flags[actual_flags.index('--compilation-config') + 1]) == compilation
    bound['extra_args'] = old_server.config['extra_args']
    if 'port' in bound:
        bound['port'] = old_server.config['port']
    assert bound == old_server.config
    sockets = []
    try:
        for port in range(22640, 22646):
            probe = socket.socket(); probe.bind(('127.0.0.1', port)); sockets.append(probe)
    finally:
        for probe in sockets: probe.close()
    assert shutil.disk_usage(RUNTIME).free >= 64 * 2**30
    decision = ('One native MTP2 graph-bucket experiment from the strict48.66-48.95% control. '
        'Exact native CPU descriptor methods remove conditional padding for uniform3-query batches '
        'of95..128requests while keeping every old size and maximum640. This is a source/config '
        'hypothesis, not observed per-call coverage or a speed forecast. Extra captures may consume '
        'cache memory or regress performance. Keep all34 executable/helper bytes, target/assistant '
        'QAT/BF16, standard verifier, M32/local2D/q5, B128/768lanes/all129tasks and weights, '
        'P32768/.97KV/.03reserve, initial14K, setup16/CPU26/RAM200GiB/FD4096 unchanged. '
        'One exclusiveGPUs0-5/208GiBqueue/1800s whole,480warm/120measured. Preserve startup '
        'memory, native capture, zero campaign preemption/context/task, source/work and hardware '
        'gates. Track same-window native-step MFU, prefill/generation, power/energy and DRAM/PCIe. '
        'No GPU6, quality-rule change, uniform32K,600s/alltenwindows or equivalent-quality job promotion.')
    spec['user_policy'] = decision
    write(PREP / 'run_spec.json', spec)
    write(PREP / 'CPU_preparation.json', dict(passed=True, configuration_exact_inverse=True,
        unchanged_executable_helper_files=len(hashes) - 1, compilation_config=compilation,
        initial_state_sha256=sha(initial), frozen_server_binding_forwarding_passed=True,
        external_ADK_construction_mocked=True, native_MTP2_and_matching_joint_witness_validated=True,
        native_descriptor_source_sha256=sha(descriptor_path), added_sizes=descriptor['added_requested_sizes'],
        scope='CPU source/config/actual host forwarding only. Native GPU graph capture, memory and all original work/error/quality gates remain required.'))
    write(PREP / 'contract.json', dict(decision=decision))
    (PREP / 'README.md').write_text('# One native MTP2 dense-capture short screen\n\n' + decision + '\n')
    s = importlib.util.spec_from_file_location('source_inverse', BASE / 'preparation/query3_M32_v502_cache/prepare.py')
    derive = importlib.util.module_from_spec(s); s.loader.exec_module(derive)
    old_kind = 'native_MTP2_P32768_CG640_mem97_wm3_fd'
    new_kind = 'native_MTP2_densegraphs_P32768_mem97_wm3_fd'
    positive = BASE / 'preparation/retain_and_audit_v502_dense3.py'
    rejection = BASE / 'preparation/retain_and_audit_v502_dense3_rejection.py'
    gpu = BASE / 'preparation/retain_and_audit_v502_dense3_gpu.py'
    common = [(old_kind, new_kind), ('retain_and_audit_v502_mtp2_gpu.py', gpu.name)]
    proofs = [derive.derive(BASE / 'preparation/retain_and_audit_v502_mtp2.py', positive, common)]
    proofs.append(derive.derive(BASE / 'preparation/retain_and_audit_v502_mtp2_rejection.py', rejection,
                              [pair for pair in common if pair[0] != 'retain_and_audit_v502_mtp2_gpu.py']))
    proofs.append(derive.derive(BASE / 'preparation/retain_and_audit_v502_mtp2_gpu.py', gpu, [(old_kind, new_kind)]))
    write(PREP / 'closure_derivation.json', dict(passed=True, derivations=proofs,
        original_work_source_hardware_and_zero_campaign_error_guards_preserved=True,
        actual_requested_graph_config_checked_against_new_exact_preparation=True))
    sources = [Path(__file__), Path(derive.__file__), descriptor_path,
        BASE / 'preparation/audit_MTP2_dense_descriptors_v502_cache.py',
        PRIOR / 'closed_audit_v502_cache.json', positive, rejection, gpu]
    sources += [p for p in PREP.rglob('*') if p.is_file()]
    pins = {**old_job['source_sha256'], **{str(p): sha(p) for p in sources}}
    job = deepcopy(old_job)
    job.update(label='adk-e2b-qat-native-MTP2-densegraphs-20261020-v502-cache',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(CODE / 'inference_adk_qat_mtp2_fd_adk.py'),
                 '--spec', str(PREP / 'run_spec.json'), '--output', '{output}'],
        source_sha256=pins, decision=decision)
    validate(job); write(PREP / 'job.json', job)
    for worker, name, suffix in [(positive, 'closure_job.json', 'closure'), (rejection, 'rejection_job.json', 'rejection')]:
        audit_job = deepcopy(read(PRIOR / 'closure_job.json'))
        audit_job.update(label='adk-e2b-qat-MTP2-densegraphs-' + suffix + '-CPU-20261020-v502-cache',
            command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(CODE / 'inference_adk_qat_retention_run.py'),
                     '--script', str(worker), '--output', '{output}'],
            source_sha256={**read(PRIOR / 'closure_job.json')['source_sha256'], **pins,
                           str(PREP / 'job.json'): sha(PREP / 'job.json')},
            decision='Original strict success or separate invalid-ledger rejection only; exact current graph configuration replaces the old expected list. No other tolerance or source/work/quality guard changes.')
        validate(audit_job); write(PREP / name, audit_job)
    print(json.dumps(dict(prepared=True, source_pins=len(pins), unchanged_helpers=len(hashes) - 1,
                          capture_sizes=len(compilation['cudagraph_capture_sizes']), exact_config_inverse=True, GPU_enqueued=False)))
