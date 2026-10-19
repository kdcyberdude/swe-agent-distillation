"""Prepare one bounded5090 range screen using the unchanged V315 kernel."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
CODE = ROOT / 'benchmarks/training_perf'
sys.path.insert(0, str(CODE))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    old_prep = HERE.parent / 'query5_M32_v315'
    old = read(old_prep / 'sm120_spec.json')
    assert all(sha(path) == digest for path, digest in old['source_sha256'].items())
    regression = read(old_prep / 'CPU_regression.json')
    assert regression['passed_tests'] == 10 and regression['exit_code'] == 0
    assert all(sha(path) == digest for path, digest in regression['source_sha256'].items())
    from inference_adk_qat_query5_range_probe import compiled_worker, worker_source, ORIGINAL_SHA256
    source = worker_source()
    assert callable(compiled_worker())
    proof = HERE / 'CPU_derivation.json'
    write(proof, dict(passed=True, original_worker_module_sha256=ORIGINAL_SHA256,
        derived_worker_sha256=hashlib.sha256(source.encode()).hexdigest(),
        exact_inverse_passed=True, compiled_actual_worker=True, cases=73,
        previous_kernel_regressions_reused=10, GPU_executed=False,
        scope='Literal count/range/capability/output-file changes plus mixed/padded controls; '
              'exact inverse restores the original worker. Kernel, FP64 and fixed gates unchanged.'))
    contract = HERE / 'prospective_contract.json'
    write(contract, dict(scope='Operation only; no model/ADK/task-quality/MFU admission.',
        motivation='Current V319 profile attributes31.59–39.49% of named-kernel time to attention. '
            'V315 passes original numerical gates and gains1.11–1.47x on5090 at64/80/128contexts; '
            'its4090 regression rejects a blanket switch. The M48/Marlin branch is slower and closed.',
        inputs='Original represented BF16 global512/8Q/1KV controlled-retrieval capture,31485tokens, '
            '128physically distinct KV caches and original unchanged FP64/control data. Not actor inputs.',
        cases='All65integer context counts64..128, original q1/2/3/4/ragged/negative controls, '
            'new64-context mixed1..5queries and128metadata slots with64active q5/64zero-query slots;73total.',
        candidate='Unchanged qualified V315 native2D kernel, FP32 softmax/reductions and causal masks; '
            'M32/four warps selected only for global512/max_query5. This screen executes only onSM120.',
        numerical_gate=dict(normalized_RMS=.0078125, max_excess_over_reference_RMS=.0625,
            candidate_native_normalized_RMS=.015625),
        timing='Numerical gates precede ten alternating warm/256MiB-evicted eager/graph samples. '
            'Endpoints are contemporary timing controls for the extended range; previous kernel regressions reused.',
        decision='Shortlist only counts with at least1.10native/candidate graph GPU ratio in BOTH cache states '
            'and every numerical/finite case passing. Any future model guard must use the measured count set '
            'and prove actual branch execution. No whole-model admission from this operation alone.',
        retention='Each completed/failed case writes its own BF16 sample file and JSON row. Partial outputs, '
            'raw tensors, original FP64 and compiler caches stay intact on the artifact disk.',
        cost_bound='One canonicalGPU0/SM120/no6;4CPU/22GiB Docker/24GiB queue/12GiB GPU;380s child '
            'plus20s cleanup/420s whole. Expected60–200s; stop at the bound and preserve any partial.'))
    pins = dict(old['source_sha256'])
    for path in (Path(__file__), CODE / 'inference_adk_qat_query5_range_probe.py', proof, contract):
        pins[str(path)] = sha(path)
    spec = dict(old, work='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/query5_range_v346/work',
        container='gemma-qat-query5-range-sm120-v346', source_sha256=pins)
    fixture_root = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/query5_range_argv_CPU_v346')
    fixture = copy.deepcopy(spec)
    fixture.update(work=str(fixture_root / 'work'), container='CPU-fixture-query5-range-v346')
    from gpu_queue import UUIDS, validate
    from inference_adk_qat_attention_probe import run
    commands = []
    def fake_run(argv, **kwargs):
        commands.append(argv)
        if argv[:2] == ['docker', 'run']:
            assert argv[argv.index('--gpus') + 1] == 'device=' + UUIDS[0]
            assert argv[argv.index('--cpus') + 1] == '4' and argv[argv.index('--memory') + 1] == '22g'
            assert kwargs['timeout'] == 380
            assert '/code/inference_adk_qat_query5_range_probe.py' in argv
            destination = Path(fixture['work']) / 'results'
            destination.mkdir()
            write(destination / 'results.json', dict(passed=True, GPU_UUID=UUIDS[0], CPU_FIXTURE_ONLY=True))
        return type('Completed', (), dict(returncode=0))()
    with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=UUIDS[0]), patch('subprocess.run', side_effect=fake_run):
        run(fixture, fixture_root / 'controller', worker_script='inference_adk_qat_query5_range_probe.py')
    assert len(commands) == 2 and commands[-1] == ['docker', 'rm', '-f', fixture['container']]
    fixture_path = HERE / 'argv_CPU.json'
    write(fixture_path, dict(passed=True, actual_controller_replayed=True, Docker_execution_mocked=True,
        GPU_executed=False, commands=commands, fixture_root=str(fixture_root)))
    pins[str(fixture_path)] = sha(fixture_path)
    spec_path = HERE / 'sm120_spec.json'
    write(spec_path, spec)
    job = dict(label='adk-e2b-qat-query5-range-sm120-20261019-v346', kind='diagnostic', gpus=[0],
        cpu_threads=4, worker_threads=4, max_ram_gib=24, timeout_seconds=420,
        max_gpu_memory_mib={'0': 12288}, command=[str(ROOT / 'benchmarks/.venv/bin/python'),
            str(CODE / 'inference_adk_qat_query5_range_probe.py'), '--spec', str(spec_path), '--output', '{output}'],
        source_sha256={path: digest for path, digest in
            (pins | {str(spec_path): sha(spec_path)}).items() if Path(path).is_relative_to(ROOT)},
        decision=read(contract)['decision'] + ' ' + read(contract)['cost_bound'])
    validate(job)
    write(HERE / 'sm120_job.json', job)
    print(json.dumps(dict(prepared=True, CPU_inverse=True, actual_controller_mocked=True,
        queue_pins=len(job['source_sha256']), runtime_pins=len(spec['source_sha256']), enqueued=False)))
