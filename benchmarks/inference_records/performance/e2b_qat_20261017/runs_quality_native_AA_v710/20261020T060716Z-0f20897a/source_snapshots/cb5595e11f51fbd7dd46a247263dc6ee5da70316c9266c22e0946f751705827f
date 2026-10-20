"""Freeze one full ADK q5 screen using the closed V331 host/state cohort."""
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
CODE = ROOT / 'benchmarks/training_perf'
BASE = HERE.parents[1]
PRIOR = HERE.parent / 'mtp4_M32_mem200_state14_v331'
WITNESS = HERE.parent / 'mtp4_M32_query5_v349'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_mtp4_M32_query5_mem200_state14_v353b')
PORT = 21153


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    if path.exists():
        assert read(path) == value
        return
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    joint = read(WITNESS / 'closed_audit_v352.json')
    assert joint['witness_passed'] and len(joint['per_architecture']) == 2
    assert all(row['witness_passed'] and row['fresh_reconciliation']['completed_requests'] == 207
        and row['fresh_comparison']['native_repeat_passed'] and row['fresh_comparison']['candidate_passed']
        for row in joint['per_architecture'])
    job, spec = read(PRIOR / 'job.json'), read(PRIOR / 'run_spec.json')
    profiler_fix = HERE.parent / 'CPU_profile_output_fix_regression_v335.json'
    fix = read(profiler_fix)
    assert fix['passed'] and fix['tests'] == 4
    removed = {}
    for name in ('inference_adk_qat_cpu_stacks.py', 'test_inference_adk_qat_cpu_stacks.py'):
        path = str(CODE / name)
        assert sha(path) == fix['source_sha256'][path]
        removed[path] = job['source_sha256'].pop(path)
    write(HERE / 'omitted_profiler_dependencies.json', dict(original_pins=removed,
        correction_sha256=sha(profiler_fix), reason='Warmup CPU collector omitted from this screen.'))
    assert all(sha(path) == digest for path, digest in job['source_sha256'].items())
    for arch in ('sm120', 'sm89'):
        witness_job = read(WITNESS / f'{arch}_job_v351.json')
        assert all(sha(path) == digest for path, digest in witness_job['source_sha256'].items())
        job['source_sha256'].update(witness_job['source_sha256'])
    prior_audit = read(PRIOR / 'closed_audit.json')
    assert prior_audit['source_pins_verified'] == len(read(PRIOR / 'job.json')['source_sha256'])
    assert prior_audit['hardware_artifacts_verified'] == 21
    prior_prepared = Path(spec['prepared'])
    assert all(sha(prior_prepared / name) == digest for name, digest in spec['prepared_sources_sha256'].items())
    RUNTIME.mkdir(exist_ok=False)
    prepared = RUNTIME / 'prepared'
    shutil.copytree(PRIOR / 'prepared_sources', prepared)
    state = RUNTIME / 'compaction_state'
    state.mkdir()
    # Match the same initial14K state, including counters, rather than editing it.
    initial = PRIOR / 'compaction_state_initial.json'
    assert read(initial)['threshold'] == 14000 and read(initial)['backoffs'] == 10
    for target in (state / 'state.json', HERE / 'compaction_state_initial.json'):
        shutil.copyfile(initial, target)
        assert sha(initial) == sha(target)
    original = read(PRIOR / 'prepared_sources/run-config.json')
    config = copy.deepcopy(original)
    assert original['memory_gib'] == 200 and original['cpu_threads'] == 24
    config.update(port=PORT, compaction_state_dir=str(state))
    flag = config['vllm_extra_args'].index('--worker-extension-cls') + 1
    assert config['vllm_extra_args'][flag] == 'inference_adk_qat_mtp_prefill_worker.MtpPrefillWorkerExtension'
    config['vllm_extra_args'][flag] = 'inference_adk_qat_mtp_query5_worker.MtpQuery5WorkerExtension'
    inverse = copy.deepcopy(config)
    inverse['vllm_extra_args'][flag] = original['vllm_extra_args'][flag]
    inverse.update({key: original[key] for key in ('port', 'compaction_state_dir')})
    assert inverse == original
    (prepared / 'run-config.json').write_text(json.dumps(config, indent=2) + '\n')
    for name in ('inference_adk_qat_mtp_query5_worker.py', 'inference_adk_qat_query5_policy.py',
            'inference_adk_qat_query5_tile.py'):
        shutil.copyfile(CODE / name, prepared / name)
        spec['prepared_sources_sha256'][name] = sha(CODE / name)
    spec['prepared_sources_sha256']['run-config.json'] = sha(prepared / 'run-config.json')
    spec.update(prepared=str(prepared), records=str(BASE / 'runs_mtp4_M32_query5_mem200_state14_v353'),
        query5_model_witness=str(WITNESS / 'closed_audit_v352.json'),
        query5_model_witness_sha256=sha(WITNESS / 'closed_audit_v352.json'))
    spec.pop('cpu_stack_profile')
    policy = ('One bounded full-serving screen after both207response M32/q5/M32 witnesses and73fixed '
        'BF16/FP64 operation cases pass. Preserve closed V331 QAT/BF16/MTP4/standard/V2/uni/async, '
        'local2D/M32, DP6/API6/B128/P8192/setup8/.95KV,32K ceiling, actor/tools/decoding/caps and '
        'byte-exact initial14K adaptive state. Change only worker to the measured-count5090 q5 guard '
        'and fresh namespaces; keep4090 native. Omit the failed V331 warmup-only CPU collector. '
        'Native24CPU quota and26queue affinity,200GiB Docker/208GiB queue,480warm+120measure,1800s '
        'outer bound, exclusiveGPUs0–5/no6. Reuse unchanged hardware/step/retention observers. '
        'Retain all partials/failures and separately report full-campaign/measured context errors. '
        'Measure useful MFU, uncached prefill/sample/completed-output rates, board energy/power, '
        'DRAM/PCIe and host pressure over the same interval. Dynamic trajectories do not establish '
        'causal speedup, unchanged task accuracy or600s/all-ten-minute >50% qualification.')
    spec['user_policy'] = policy
    sys.path.insert(0, str(CODE))
    from inference_adk_qat_mtp_adk import validate_inputs
    from gpu_queue import validate
    validate_inputs(spec, draft_tokens=4)

    # Bind actual frozen server/Docker functions, intercepting model construction.
    module = types.ModuleType('adk_submission')
    module.VllmConfig = lambda **kwargs: kwargs
    class Server:
        def __init__(self, config, **kwargs):
            self.config = config
    module.VllmServer = Server
    module.discover_adapters = lambda *args, **kwargs: types.SimpleNamespace(adapters={})
    swe = types.ModuleType('swegemma.config')
    swe.ALLOWED_ADAPTER_EXTENSIONS = ()
    node = next(n for n in ast.parse((prepared / 'runtime.py').read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == 'server_objects')
    namespace = dict(SUBMISSION=Path('/submission'))
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(prepared / 'runtime.py'), 'exec'), namespace)
    with patch.dict(sys.modules, {'adk_submission': module, 'swegemma.config': swe}):
        old, _ = namespace['server_objects'](original)
        new, _ = namespace['server_objects'](config)
    inverse = copy.deepcopy(new.config)
    inverse['extra_args'][inverse['extra_args'].index('--worker-extension-cls') + 1] = old.config['extra_args'][old.config['extra_args'].index('--worker-extension-cls') + 1]
    inverse['port'] = old.config['port']
    assert inverse == old.config
    node = next(n for n in ast.parse((prepared / 'benchmark.py').read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == 'docker_command')
    namespace = dict(Path=Path, IMAGE=spec['image'])
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(prepared / 'benchmark.py'), 'exec'), namespace)
    command = namespace['docker_command'](config | dict(submission_dir=str(prepared / 'mini-swe-submission')),
        prepared, RUNTIME / 'CPU_argv_only', 'unused-q5-v353-probe')
    assert command[command.index('--cpus') + 1] == '24' and command[command.index('--memory') + 1] == '200g'
    assert command[command.index('--gpus') + 1] == '"device=0,1,2,3,4,5"'
    assert sum(str(arg).endswith(':/assistant:ro') for arg in command) == 1
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', PORT))
    write(HERE / 'pre_admission_CPU.json', dict(passed=True, actual_runtime_kwargs=new.config,
        Docker_argv=command, config_identity_except_worker_and_namespace=True,
        same_initial_state_sha256=sha(initial), removed_failed_warmup_CPU_collector=True,
        port_bind_close_passed=True, scope='Actual frozen binding functions with model construction intercepted.'))
    write(HERE / 'run_spec.json', spec)
    shutil.copytree(prepared, HERE / 'prepared_sources')
    write(HERE / 'admission_decision.json', dict(decision=policy,
        cheaper_evidence='Actual constructor/argv replay,414 full-model responses and73represented-input FP64 '
            'cases cannot establish loaded DP6/graph scheduling, useful-work rates, preemptions or energy/bandwidth.',
        cost='One exclusive0–5 screen,26CPUs/208GiB queue,200GiB Docker,480warm+120measure/1800s outer.',
        numerical_quality='All original fixed numerical and zero-loss paired-quality gates remain. No serving promotion.'))
    job.update(label='adk-e2b-qat-MTP4-M32-query5-mem200-state14-20261019-v353',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(CODE / 'inference_adk_qat_mtp4_adk.py'),
            '--spec', str(HERE / 'run_spec.json'), '--output', '{output}'], decision=policy)
    added = [Path(__file__), profiler_fix, WITNESS / 'closed_audit_v352.json', WITNESS / 'close_GPU_v352.py',
        PRIOR / 'closed_audit.json', *[path for path in HERE.rglob('*') if path.is_file()]]
    job['source_sha256'].update({str(path): sha(path) for path in added})
    validate(job)
    write(HERE / 'job.json', job)
    print(json.dumps(dict(prepared=True, label=job['label'], source_pins=len(job['source_sha256']),
        CPU_binding_passed=True, enqueued=False)))
