"""Prepare two operation jobs only after the real CPU342 occupancy build passes."""
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
PREP = HERE.parent
SCRIPTS = ROOT / 'benchmarks/training_perf'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    build_job = read(HERE / 'build_job_v342.json')
    queue = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / build_job['label']
    receipt = read(queue / 'receipt.json')
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    assert read(queue / 'job.json') == build_job
    assert read(queue / 'launch.json')['source_sha256'] == build_job['source_sha256']
    build = Path(read(HERE / 'build_plan_v342.json')['work'])
    compiled = read(build / 'build.json')
    assert compiled['passed'] and not compiled['CUDA_initialized']
    assert len(compiled['compiled_partition_checks']) == 20
    assert sha(build / 'adapter.so') == compiled['adapter_sha256']
    assert sha(SCRIPTS / 'inference_adk_qat_marlin_launch.cpp') == compiled['source_sha256']
    assert sha(PREP / 'marlin_dispatch_source_v336/scalar_type.hpp') == compiled['header_sha256']
    proof = HERE / 'build_admission_v342.json'
    write(proof, dict(receipt=receipt, build=compiled, compiled_library=str(build / 'adapter.so'),
        scope='Actual CPU342 compile/export/compiled-partition/NULL-guard pass only; dynamic native ABI and '
              'every public native output word remain mandatory GPU checks before timing.'))
    contract = HERE / 'prospective_contract_v341.json'
    old_contract = read(PREP / 'projection_operation_v37/prospective_contract.json')
    write(contract, dict(state='Prospective before any GPU341 result',
        motivation='Current closed V319 profile spends41.48–50.44% of summed named-kernel time '
                   'in Marlin; separate graph spans are not attributed. Other native Triton, '
                   'Humming and blanket BF16-cache proposals were rejected or not justified. '
                   'Test two source-derived128-thread launch layouts against the default dispatcher '
                   'without changing CUDA kernel bodies or retaining decoded weights.',
        inputs=old_contract['input'], checkpoint=old_contract['checkpoint'],
        numerical_gate=old_contract['numerical_gate'], old_gate=old_contract['old_gate'],
        candidates=['Native compiled M64/K64/N128/128threads/one CTA',
                    'Native compiled M48/K64/N128/128threads/two CTAs'],
        occupancy='Actual CUDA occupancy must permit two resident CTAs for the48-row candidate. '
                  'Its native floor-based row splitting covers every row including32-row tails; '
                  'CPU342 executes the actual compiled partition helper in20 geometry/mode cases.',
        mandatory_control='Default ABI matches every BF16 public-native output word in all12cases '
                          'before candidate timing. No new precision, atomic add or reduced reduction.',
        timing='Same ten rotated warm/evicted256MiB CUDA-event and synchronized-wall samples '
               'as V39, now for both eager and actual CUDA graphs. First warmup/capture excluded.',
        cost_bound=old_contract['cost_bound'],
        decision='Existing actual inputs/FP64 and native source/CPU controls remove cheaper '
                 'uncertainty. CUDA execution is required for configuration validity and speed. '
                 'At least10% graph improvement in both cache states at a tested geometry, '
                 'plus every fixed numerical gate for that provider, licenses further geometry '
                 'checks only. Preserve failed providers; no blanket switch or MFU extrapolation.',
        limitations='M128/8192 only; no intermediate rows, model binding, ADK gain, sustained600s '
                    'or unchanged task-accuracy qualification. Same fixed original quality gates.',
        whole_model_trial_admitted=False))
    paths = [Path(path) for path in build_job['source_sha256']]
    paths += [Path(__file__), proof, contract, build / 'adapter.so', build / 'build.json',
        HERE / 'controller_derivation_v341.json', HERE / 'probe_CPU_regression_v341.json']
    paths += [SCRIPTS / name for name in ('inference_adk_qat_marlin_launch_probe.py',
        'inference_adk_qat_marlin_operation_run.py', 'test_inference_adk_qat_marlin_launch_probe.py')]
    sys.path.insert(0, str(SCRIPTS))
    from inference_adk_qat_marlin_operation_run import run
    fixture_root = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/marlin_launch_argv_fixture_v341')
    fixtures = []
    for arch, gpu in (('sm120', 0), ('sm89', 2)):
        old = read(PREP / f'projection_operation_v39/{arch}_spec.json')
        old_spec_path = PREP / f'projection_operation_v39/{arch}_spec.json'
        sources = {path: sha(Path(path)) for path in old['source_sha256'] if Path(path) != old_spec_path}
        sources.update({str(path): sha(path) for path in paths})
        spec = dict(old, adapter=str(build),
            work=f'/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/marlin_launch_{arch}_v341/work',
            container=f'gemma-qat-marlin-launch-{arch}-v341', source_sha256=sources)
        fixture = dict(spec, work=str(fixture_root / arch / 'work'))
        fixture_output = fixture_root / arch / 'output'
        from gpu_queue import UUIDS
        expected = UUIDS[gpu]
        commands = []
        def fake_run(argv, **kwargs):
            commands.append(argv)
            if argv[:2] == ['docker', 'run']:
                assert 'device=' + expected in argv
                assert f'type=bind,src={build},dst=/adapter,readonly' in argv
                assert argv[argv.index('--cpus') + 1] == '4'
                assert argv[argv.index('--memory') + 1] == '22g'
                assert kwargs['timeout'] == 380
                assert '/code/inference_adk_qat_marlin_launch_probe.py' in argv
                destination = Path(fixture['work']) / 'results'
                destination.mkdir()
                write(destination / 'results.json', dict(passed=True, GPU_UUID=expected))
            return None
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': expected}), \
                patch('inference_adk_qat_marlin_operation_run.subprocess.run', fake_run):
            run(fixture, fixture_output, projection=True,
                worker_script='inference_adk_qat_marlin_launch_probe.py')
        assert len(commands) == 2 and commands[-1] == ['docker', 'rm', '-f', fixture['container']]
        observed = dict(arch=arch, real_controller_executed=True, Docker_calls_mocked=True,
                        GPU_executed=False, launch_sha256=sha(fixture_output / 'launch.json'))
        fixtures.append(observed)
        fixture_path = HERE / f'{arch}_argv_fixture_v341.json'
        write(fixture_path, observed)
        sources[str(fixture_path)] = sha(fixture_path)
        spec_path = HERE / f'{arch}_spec_v341.json'
        write(spec_path, spec)
        job = dict(label=f'adk-e2b-qat-Marlin-launch-{arch}-20261019-v341', kind='diagnostic',
            gpus=[gpu], cpu_threads=4, worker_threads=4, max_ram_gib=24, timeout_seconds=420,
            max_gpu_memory_mib={str(gpu): 12288},
            command=[str(ROOT / 'benchmarks/.venv/bin/python'),
                str(SCRIPTS / 'inference_adk_qat_marlin_launch_probe.py'), '--spec', str(spec_path),
                '--output', '{output}'], source_sha256={path: digest for path, digest in
                    {**sources, str(spec_path): sha(spec_path)}.items() if Path(path).is_relative_to(ROOT)},
            decision='One bounded native Marlin128-thread occupancy operation screen after '
                'actual CPU342 compilation/export/compiled-partition checks and focused CPU regressions. Same six '
                'original QAT matrices, M128/8192, represented BF16 inputs and unchanged64-row/all-'
                'column FP64/semantic gates. Default ABI must reproduce every native output word '
                'before timing. Existing compiled kernels with M64/oneCTA control and M48/twoCTA '
                'candidate; native floor-based row partition covers all tails. Runtime occupancy '
                'and shared-memory validator must pass; same stream/non-atomic FP32 reduction. Ten rotated warm/256MiB-'
                'evicted samples for eager and actual CUDA graphs. One canonical GPU0 or2/no6, '
                '4CPU/24GiB queue/22GiB Docker/12GiB GPU/380s plus20s cleanup/420s whole. '
                'Retain every failure. No new weight cache, full-model, intermediate-row, '
                'ADK MFU,600s or task-accuracy promotion.')
        from gpu_queue import validate
        validate(job)
        write(HERE / f'{arch}_job_v341.json', job)
    write(HERE / 'argv_fixture_v341.json', dict(passed=True, fixtures=fixtures,
        scope='Actual unchanged controller plus one read-only adapter mount; Docker operations '
              'mocked only in these CPU fixtures. No GPU, numerical or timing claim.'))
    print(json.dumps(dict(prepared=True, jobs=2, fixtures=len(fixtures))))
