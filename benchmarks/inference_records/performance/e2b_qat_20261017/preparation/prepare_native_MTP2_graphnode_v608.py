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
PREP = BASE / 'preparation/native_MTP2_graphnode_nsys5_fd_v608'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_MTP2_graphnode_nsys5_fd_v608')

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')
if __name__ == '__main__':
    prior = BASE / 'preparation/native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'
    old_spec, old_job = (read(prior / 'run_spec.json'), read(prior / 'job.json'))
    closed = read(prior / 'closed_audit_v502_cache.json')
    assert closed['valid_short_screen'] and (not closed['metrics']['context_failures']) and (not closed['metrics']['task_errors'])
    assert not any(closed['campaign_preemptions_by_rank'].values())
    assert read(prior / 'per_gpu_work_v502_cache.json')['passed']
    assert all((sha(path) == digest for path, digest in old_job['source_sha256'].items()))
    old_profile = BASE / 'preparation/mtp4_M32_nsys_v319'
    assert read(old_profile / 'closed_audit.json')['hardware_artifacts_verified'] == 21
    trace_source = BASE / 'preparation/mtp_uni_nsys_v261'
    trace_job = read(trace_source / 'job.json')
    PREP.mkdir()
    RUNTIME.mkdir()
    prepared = RUNTIME / 'prepared'
    prepared.mkdir()
    for name, digest in old_spec['prepared_sources_sha256'].items():
        source = prior / 'prepared_sources' / name
        assert sha(source) == digest
        target = prepared / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for name in ['nsys_python.py', 'nsys_config.json']:
        source = trace_source / 'prepared_sources' / name
        assert sha(source) == trace_job['source_sha256'][str(source)]
        shutil.copyfile(source, prepared / name)
    (prepared / 'nsys_python.py').chmod(493)
    assert '--duration=5' in read(prepared / 'nsys_config.json')['flags']
    nsys_config = read(prepared / 'nsys_config.json')
    prior_nsys = deepcopy(nsys_config)
    assert nsys_config['flags'].count('--cuda-graph-trace=graph') == 1
    nsys_config['flags'][nsys_config['flags'].index('--cuda-graph-trace=graph')] = '--cuda-graph-trace=node'
    inverse_nsys = deepcopy(nsys_config)
    inverse_nsys['flags'][inverse_nsys['flags'].index('--cuda-graph-trace=node')] = '--cuda-graph-trace=graph'
    assert inverse_nsys == prior_nsys
    (prepared / 'nsys_config.json').write_text(json.dumps(nsys_config, indent=2) + '\n')
    benchmark = prepared / 'benchmark.py'
    original_source = benchmark.read_text()
    anchor = "'-v', f'{prepared}:/reproduction:ro', '-v', f'{directory}:/kaggle/working',"
    mount = "\n            '-v', '/home/kd/.local/opt/nvidia/nsight-systems/2026.3.2:/nsys:ro',"
    assert original_source.count(anchor) == 1 and '/nsys:ro' not in original_source
    derived = original_source.replace(anchor, anchor + mount)
    assert derived.replace(anchor + mount, anchor) == original_source
    ast.parse(derived)
    benchmark.write_text(derived)
    original = read(prepared / 'run-config.json')
    config = deepcopy(original)
    assert original['native_vllm_python'] == '/usr/bin/python3' and original['gpu_memory_utilization'] == 0.97
    assert '--profiler-config' not in original['vllm_extra_args']
    initial = BASE / 'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial) == '6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    state = RUNTIME / 'compaction_state'
    state.mkdir()
    shutil.copyfile(initial, state / 'state.json')
    config.update(port=22434, compaction_state_dir=str(state), native_vllm_python='/reproduction/nsys_python.py')
    config['vllm_extra_args'] += ['--profiler-config', json.dumps(dict(profiler='cuda'))]
    inverse = deepcopy(config)
    inverse.update({k: original[k] for k in ['port', 'compaction_state_dir', 'native_vllm_python']})
    inverse['vllm_extra_args'] = inverse['vllm_extra_args'][:-2]
    assert inverse == original
    (prepared / 'run-config.json').write_text(json.dumps(config, indent=2) + '\n')
    hashes = {name: sha(prepared / name) for name in old_spec['prepared_sources_sha256']}
    assert {name for name in hashes if hashes[name] != old_spec['prepared_sources_sha256'][name]} == {'benchmark.py', 'run-config.json'}
    hashes.update({name: sha(prepared / name) for name in ['nsys_python.py', 'nsys_config.json']})
    fake = types.ModuleType('adk_submission')
    fake.VllmConfig = lambda **kwargs: kwargs

    class Server:

        def __init__(self, config, **kwargs):
            self.config = config

        def build_cmd(self):
            return ['/usr/bin/python3', '-m', 'vllm.entrypoints.openai.api_server']
    fake.VllmServer = Server
    fake.discover_adapters = lambda *a, **k: types.SimpleNamespace(adapters={})
    swe = types.ModuleType('swegemma.config')
    swe.ALLOWED_ADAPTER_EXTENSIONS = ()
    node = next((n for n in ast.parse((prepared / 'runtime.py').read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'server_objects'))
    namespace = dict(SUBMISSION=Path('/submission'))
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<frozen-server-binding>', 'exec'), namespace)
    with patch.dict(sys.modules, {'adk_submission': fake, 'swegemma.config': swe}):
        old_server, _ = namespace['server_objects'](original)
        new_server, _ = namespace['server_objects'](config)
    inverse = deepcopy(new_server.config)
    inverse['extra_args'] = inverse['extra_args'][:-2]
    assert inverse == old_server.config
    assert new_server.build_cmd()[0] == '/reproduction/nsys_python.py'
    assert [old_server.build_cmd()[0], *new_server.build_cmd()[1:]] == old_server.build_cmd()
    node = next((n for n in ast.parse(derived).body if isinstance(n, ast.FunctionDef) and n.name == 'docker_command'))
    namespace = dict(Path=Path, IMAGE=old_spec['image'])
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<frozen-docker-binding>', 'exec'), namespace)
    docker = namespace['docker_command'](config | dict(submission_dir=str(prepared / 'mini-swe-submission')), prepared, RUNTIME / 'CPU_argv_only', 'unused-current-control-profile')
    assert docker[docker.index('--cpus') + 1] == '26' and docker[docker.index('--memory') + 1] == '200g'
    assert sum((str(x).endswith(':/assistant:ro') for x in docker)) == 1
    assert sum((str(x).endswith(':/nsys:ro') for x in docker)) == 1
    assert docker[docker.index('--gpus') + 1] == '"device=0,1,2,3,4,5"'
    probes = []
    try:
        for port in range(22434, 22440):
            probe = socket.socket()
            probe.bind(('127.0.0.1', port))
            probes.append(probe)
    finally:
        for probe in probes:
            probe.close()
    assert shutil.disk_usage(RUNTIME).free >= 64 * 2 ** 30
    write(PREP / 'CPU_preparation.json', dict(passed=True, configuration_exact_inverse=True, Docker_bind_exact_inverse=True, unchanged_original_files=len(old_spec['prepared_sources_sha256']) - 2, actual_mocked_native_command=new_server.build_cmd(), Docker_argv=docker, original_profiler_sources_reused=True, initial_state_sha256=sha(initial), scope='Actual frozen binding functions with ADK construction mocked. No container/model/GPU startup. Reuse unchanged supervised-profiler and numerical checks; no arithmetic changes.'))
    policy = 'Diagnostic of audited P32768/graph640/memory.97/watermark.03 with unchanged QAT/BF16/MTP2 standard verifier/M32/local2D/guardedq5,TP1PP1DP6API6B128/context32768/setup16/26CPU/200GiB Docker and exact14Kinitial state. Only existing supervised5second CUDA node trace, readonly Nsight mount/native profiler flag,hostFD4096and fresh namespaces differ. All kernel/assistant/model/sampling/stopping/caps/seeds and native guards remain. NoGPU6,package upgrade or arithmetic change. Trace overhead included; diagnostic only.'
    decision = 'Both complete near32Kattention candidates pass unchanged numerical gates but are slower than M32. Current best native configuration closes48.66-48.95%useful MFU with zero campaign preemptions/context/task errors. PriorP16384trace collects whole graphs and cannot name current graph640interiors. Collect one current-best five-second node capture. Use actual graphId/graphNodeId and execution geometry; do not infer CPU gaps from capture-time node correlations. New CPU reader rejects whole-graph captures, conserves overlapping intervals, checks clocks/UUIDs and retains partial identities. The earlier node capture began7.6378seconds before measurement because the timer preceded collector/fork setup. It remains warmup-only diagnostic evidence. Correct the trigger using the actual recorded start. Select the independently audited two-draft current best: its original strict CPU closure and all-six conservation pass. The separate four-draft preparation606 was never enqueued. Preserve all original matching MTP2 composition/position witnesses and native entry guards.'
    limits = 'One exclusiveGPUs0-5 diagnostic,26CPU/208GiBqueue/200GiBDocker/1800souter,480warmup/120observation with5second capture requested at recorded measurement start+20 by the CPU-tested single-request entry. Keep64GiBstartup/16GiBruntime disk,FD4096,source/seed/error/context/preemption/work/hardware/energy and complete attempt retention guards. Native CUDA graph node trace can add significant overhead and omits whole-graph spans. Native work must close independently and trace clocks must join to the same captured work interval. No performance best,600s/alltenwindows,uniformfull32K,task quality or equivalent-quality job-cost promotion.'
    spec = deepcopy(old_spec)
    spec.update(prepared=str(prepared), prepared_sources_sha256=hashes, records=str(BASE / 'runs_native_MTP2_graphnode_nsys5_fd_v608'), kernel_profile=True, user_policy=policy + limits)
    spec['profile_controller_source_sha256'] = sha(ROOT / 'benchmarks/training_perf/inference_adk_qat_run.py')
    write(PREP / 'run_spec.json', spec)
    write(PREP / 'contract.json', dict(policy=policy, decision=decision, cost_and_limits=limits))
    (PREP / 'README.md').write_text('# Prepared current-control five-second CUDA diagnostic\n\n' + decision + '\n\n' + policy + '\n\n' + limits + '\n')
    shutil.copytree(prepared, PREP / 'prepared_sources')
    (PREP / '.gitignore').write_text('# Retain this exact small frozen agent source archive.\n!prepared_sources/submission.zip\n')
    reader_prior = BASE / 'preparation/native_current_graphnode_nsys5_fd_v597'
    reader_proof = read(reader_prior / 'CPU_node_reader_admission.json')
    assert reader_proof['passed'] and reader_proof['regressions'] == 8
    assert all(sha(Path(path)) == digest for path,digest in reader_proof['source_sha256'].items())
    for name in ('CPU_node_reader_tests.log', 'CPU_node_reader_admission.json'):
        shutil.copyfile(reader_prior / name, PREP / name)
    timer_proof = BASE / 'preparation/recorded_profile_window_v605/CPU_admission.json'
    assert read(timer_proof)['passed'] and read(timer_proof)['regressions'] == 8
    assert all(sha(Path(path)) == digest for path,digest in read(timer_proof)['source_sha256'].items())
    shutil.copyfile(timer_proof, PREP / 'CPU_profile_window_admission.json')
    fd = BASE / 'preparation/native_prefill32768_mem98_fd_v541'
    sources = [Path(__file__), BASE / 'preparation/derive_MTP2_profile_v608.py', ROOT / 'benchmarks/training_perf/inference_adk_qat_profile_mtp2.py', ROOT / 'benchmarks/training_perf/test_inference_adk_qat_profile_mtp2.py', BASE / 'preparation/derive_recorded_profile_v608.py', ROOT / 'benchmarks/training_perf/inference_adk_qat_profile_window.py', ROOT / 'benchmarks/training_perf/test_inference_adk_qat_profile_window.py', BASE / 'preparation/recorded_profile_window_v605/CPU_admission.json', BASE / 'preparation/prepare_native_P16384_profile_v546.py', BASE / 'preparation/current_best_graphnode_v595/decision.json', BASE / 'preparation/current_best_graphnode_v595/builder_derivation_v608.json', ROOT / 'benchmarks/training_perf/inference_adk_qat_nsys_nodes.py', ROOT / 'benchmarks/training_perf/test_inference_adk_qat_nsys_nodes.py', *[p for p in PREP.rglob('*') if p.is_file()], ROOT / 'benchmarks/training_perf/inference_adk_qat_fd_run.py', ROOT / 'benchmarks/training_perf/test_inference_adk_qat_fd_run.py', fd / 'CPU_receipt.json', prior / 'closed_audit_v502_cache.json', prior / 'per_gpu_work_v502_cache.json', old_profile / 'closed_audit.json', old_profile / 'pre_admission_CPU.json', old_profile / 'nsys_gap_readout.json', trace_source / 'job.json', ROOT / 'benchmarks/training_perf/inference_adk_qat_nsys_gaps.py']
    job = deepcopy(old_job)
    job.update(label='adk-e2b-qat-current-best-node-nsys5-fd4096-20261020-v608', kind='diagnostic', command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(ROOT / 'benchmarks/training_perf/inference_adk_qat_profile_mtp2.py'), '--spec', str(PREP / 'run_spec.json'), '--output', '{output}'], source_sha256={**old_job['source_sha256'], **{str(p): sha(p) for p in sources}}, decision=decision + policy + limits)
    write(PREP / 'job.json', job)
    print(json.dumps(dict(prepared=True, source_pins=len(job['source_sha256']), exact_inverse=True, CPU_binding_passed=True, GPU_enqueued=False)))
