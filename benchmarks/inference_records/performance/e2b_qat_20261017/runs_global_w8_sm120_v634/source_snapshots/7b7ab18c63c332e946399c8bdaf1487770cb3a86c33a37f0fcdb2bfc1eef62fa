"""Prepare the original four-case operation gate for the independently fitted M32 eight-warp tile."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
CODE = ROOT / 'benchmarks/training_perf'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/global_M32_W8_operation_v634')
spec = importlib.util.spec_from_file_location('derive_original_operation', HERE.parent / 'query3_M32_v502_cache/prepare.py')
derive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(derive)


if __name__ == '__main__':
    sys.path.insert(0, str(CODE))
    from gpu_queue import UUIDS, validate
    from inference_adk_qat_marlin_operation_run import run
    closed = derive.read(HERE / 'closed_compile.json')
    assert closed['passed'] and closed['all_shared_fits'] and closed['source_pins_verified'] == 16
    assert len(closed['rows']) == 4
    assert all(r['shared_bytes'] == 98304 and r['options'] == dict(num_warps=8, num_stages=3)
               for r in closed['rows'] if r['label'] == 'M32_W8_V512')
    worker = CODE / 'inference_adk_qat_global_w8_probe.py'
    closure = CODE / 'inference_adk_qat_global_w8_closure.py'
    tests = CODE / 'test_inference_adk_qat_global_w8_closure.py'
    proofs = [derive.derive(CODE / 'inference_adk_qat_global_small_probe.py', worker, [
        ('SMALL16', 'WARP8'), ('full-value M16/K16', 'full-value M32/K32/eight-warp'),
        ('full-valueM16/K16/V512', 'full-valueM32/K32/eight-warp/V512'),
        ('qat_global_small_operation', 'qat_global_w8_operation')])]
    proofs.append(derive.derive(CODE / 'inference_adk_qat_global_small_closure.py', closure, [
        ('global_attention_M16_K16_v502_cache', 'global_attention_M32_W8_v628'),
        ('runs_global_small_', 'runs_global_w8_'), ('e2b-small-close-', 'e2b-w8-close-'),
        ('_v502_cache', '_v634'), ('SMALL16', 'WARP8')]))
    proofs.append(derive.derive(CODE / 'test_inference_adk_qat_global_small_closure.py', tests, [
        ('inference_adk_qat_global_small_closure', 'inference_adk_qat_global_w8_closure'),
        ('SMALL16', 'WARP8')]))
    process = subprocess.run([sys.executable, '-B', '-m', 'unittest', tests.stem],
                             cwd=CODE, capture_output=True, text=True, timeout=30)
    (HERE / 'GPU_closure_CPU_tests.log').write_text(process.stdout + process.stderr)
    process.check_returncode()
    assert 'Ran 7 tests' in process.stderr
    process = subprocess.run([sys.executable, '-B', str(worker), '--cpu-controls'],
                             capture_output=True, text=True, timeout=30)
    (HERE / 'GPU_worker_CPU_controls.log').write_text(process.stdout + process.stderr)
    process.check_returncode()
    assert json.loads(process.stdout)['original_FP64_and_native_limits_unchanged']
    derive.write(HERE / 'GPU_source_derivation.json', dict(passed=True, derivations=proofs,
        entire_original_probe_worker_AST_restored=True, original_four_cases_and_FP64_limits_unchanged=True,
        original_M32_speed_reference_and_110percent_gate_unchanged=True, closure_CPU_tests=7))
    contract = ('Independently fitted full-valueM32/K32/eight-warp/three-stage tile reserves98304shared bytes, '
        'equal to the qualifiedM32 four-warp control on both offline targets. The native kernel body '
        'and represented BF16 inputs/FP32 MMA are unchanged. More warps may improve latency hiding '
        'or add synchronization/register costs; no achieved occupancy or speed is inferred. '
        'Reuse exactly the original four represented-BF16 near32K prefill cases, full validKV FP64, '
        'unchanged numerical/finite/own-graph gates and native plus qualifiedM32 controls. '
        'Only after numerics: ten alternating warm/evicted eager/graph samples. Require at least1.10 '
        'M32/candidate graph gain in both cache states and both large shapes per architecture before '
        'any model proposal. Preserve all prior slowerM64/split failures. Each physicalGPU0or2 only, '
        '4CPU/24GiBqueue/22GiBDocker/16GiBaddedGPU/380schild+20scopedcleanup/420swhole; noGPU6. '
        'Independent CPU1/8GiB/480s closure prepared first. No serving, quality, MFU or power/bandwidth promotion.')
    derive.write(HERE / 'GPU_contract.json', dict(decision=contract))
    sources = [Path(__file__), Path(derive.__file__), worker, closure, tests,
        CODE / 'inference_adk_qat_global_full_probe.py', CODE / 'inference_adk_qat_global_full_closure.py',
        CODE / 'test_inference_adk_qat_global_full_closure.py',
        CODE / 'inference_adk_qat_global_small_probe.py', CODE / 'inference_adk_qat_global_small_closure.py',
        CODE / 'test_inference_adk_qat_global_small_closure.py', HERE / 'operation_preparation_derivation_v634.json',
        HERE.parent / 'prepare_global_M32_W8_operation_v634.py', HERE / 'generated_attention.py',
        HERE / 'source_derivation.json', HERE / 'closed_compile.json', HERE / 'GPU_source_derivation.json',
        HERE / 'GPU_contract.json', HERE / 'GPU_closure_CPU_tests.log', HERE / 'GPU_worker_CPU_controls.log']
    sources = {str(p): derive.sha(p) for p in sources}
    commands, jobs = [], []
    for arch, gpu in [('sm120', 0), ('sm89', 2)]:
        prior = HERE.parent / 'global_attention_full_value_v502_cache'
        old = derive.read(prior / (arch + '_spec.json'))
        spec = copy.deepcopy(old)
        spec.update(work=str(RUNTIME / arch), adapter=str(HERE),
                    container='gemma-qat-global-M32-W8-' + arch + '-v634')
        spec['source_sha256'].update(sources)
        fixture = copy.deepcopy(spec)
        fixture.update(work=str(RUNTIME / (arch + '_argv_fixture/work')),
                       container='CPU-fixture-global-M32-W8-' + arch + '-v634')
        def fake_run(argv, **kwargs):
            commands.append(argv)
            if argv[:2] == ['docker', 'run']:
                assert argv[argv.index('--gpus') + 1] == 'device=' + UUIDS[gpu]
                assert argv[argv.index('--memory') + 1] == '22g' and kwargs['timeout'] == 380
                assert 'type=bind,src=' + str(HERE) + ',dst=/adapter,readonly' in argv
                assert '/code/' + worker.name in argv
                target = Path(fixture['work']) / 'results'
                target.mkdir()
                derive.write(target / 'results.json', dict(passed=True, GPU_UUID=UUIDS[gpu], CPU_FIXTURE_ONLY=True))
            return type('Completed', (), dict(returncode=0))()
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=UUIDS[gpu]), patch('subprocess.run', side_effect=fake_run):
            run(fixture, RUNTIME / (arch + '_argv_fixture/controller'), worker_script=worker.name)
        assert commands[-1] == ['docker', 'rm', '-f', fixture['container']]
        derive.write(HERE / (arch + '_spec.json'), spec)
        pins = {p: d for p, d in spec['source_sha256'].items() if Path(p).is_relative_to(ROOT)}
        pins[str(HERE / (arch + '_spec.json'))] = derive.sha(HERE / (arch + '_spec.json'))
        job = dict(label='adk-e2b-qat-global-M32-W8-' + arch + '-20261020-v634', kind='diagnostic',
            gpus=[gpu], cpu_threads=4, worker_threads=4, max_ram_gib=24, timeout_seconds=420,
            max_gpu_memory_mib={str(gpu): 16384}, source_sha256=pins,
            runtime_inputs_sha256={p: d for p, d in spec['source_sha256'].items() if not Path(p).is_relative_to(ROOT)},
            command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(worker), '--spec',
                     str(HERE / (arch + '_spec.json')), '--output', '{output}'], decision=contract)
        jobs.append((arch, job))
    derive.write(HERE / 'GPU_argv_CPU.json', dict(passed=True, Docker_execution_mocked=True,
                 actual_controller_paths=2, commands=commands, GPU_executed=False))
    pins = {}
    for arch, job in jobs:
        job['source_sha256'][str(HERE / 'GPU_argv_CPU.json')] = derive.sha(HERE / 'GPU_argv_CPU.json')
        validate(job)
        derive.write(HERE / (arch + '_job.json'), job)
        pins.update(job['source_sha256'])
        pins[str(HERE / (arch + '_job.json'))] = derive.sha(HERE / (arch + '_job.json'))
    job = dict(label='adk-e2b-qat-global-M32-W8-closure-CPU-20261020-v634', kind='cpu',
        gpus=[], cpu_threads=1, worker_threads=1, max_ram_gib=8, timeout_seconds=480,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(closure), '--output', '{output}'],
        source_sha256=pins, decision=contract)
    validate(job)
    derive.write(HERE / 'GPU_closure_job.json', job)
    print(json.dumps(dict(prepared=True, CPU_closure_tests=7, CPU_worker_AST_inverse=True,
        actual_controller_paths=2, GPU_job_pins=len(jobs[0][1]['source_sha256']), GPU_admitted=False)))
