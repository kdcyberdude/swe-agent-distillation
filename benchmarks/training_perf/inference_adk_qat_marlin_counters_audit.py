"""Close native Marlin counter captures without repeating GPU execution."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

from inference_adk_qat_attention_probe import IMAGE, sha
from inference_adk_qat_marlin_counters import metrics, parse_raw


def numerical(results, reference):
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    worker = json.loads((results / 'results.json').read_text())
    manifest = json.loads((reference / 'manifest.json').read_text())
    assert sha(results / 'sampled_outputs.safetensors') == worker['sampled_outputs_sha256']
    assert sha(reference / 'projection_FP64.safetensors') == manifest['FP64_file_sha256']
    saved = load_file(results / 'sampled_outputs.safetensors')
    exact = load_file(reference / 'projection_FP64.safetensors')
    checks = []
    assert set(saved) == {case['name'] for case in worker['cases']}
    for case in worker['cases']:
        actual, expected = saved[case['name']], exact[case['reference_key'] + '.FP64']
        rows = exact[case['reference_key'] + '.rows']
        assert case['reference_rows'] == rows.tolist()
        assert actual.dtype == torch.bfloat16 and expected.dtype == torch.float64
        assert actual.shape == expected.shape == (64, case['shape'][1])
        assert bool(torch.isfinite(actual).all()) and bool(torch.isfinite(expected).all())
        rms = float(expected.square().mean().sqrt())
        error = (actual.double() - expected).abs()
        floor = (expected.to(torch.bfloat16).double() - expected).abs()
        raw_rms = float(error.square().mean().sqrt()) / rms
        excess_max = float((error - floor).clamp_min(0).max()) / rms
        assert raw_rms <= .0078125 and excess_max <= .0625
        assert abs(raw_rms - case['error']['normalized_RMS_error']) < 1e-14
        assert abs(excess_max - case['error']['max_excess_over_reference_RMS']) < 1e-14
        assert case['full_finite'] and case['full_words_equal_unprofiled']
        checks.append(dict(name=case['name'], normalized_RMS_error=raw_rms,
            max_excess_over_reference_RMS=excess_max, values=actual.numel()))
    assert len(checks) == 12 and worker['passed'] and not torch.cuda.is_initialized()
    print(json.dumps(dict(passed=True, CUDA_initialized=False, checks=checks,
        sampled_outputs_sha256=sha(results / 'sampled_outputs.safetensors'),
        original_FP64_sha256=sha(reference / 'projection_FP64.safetensors'))))


def audit(job, output):
    manifest = json.loads((job / 'job.json').read_text())
    receipt = json.loads((job / 'receipt.json').read_text())
    launch = json.loads((job / 'launch.json').read_text())
    spec = json.loads(Path(manifest['command'][3]).read_text())
    assert sha(job / 'job.json') == launch['job_sha256']
    for source, digest in manifest['source_sha256'].items():
        assert sha(job / 'sources' / digest) == digest
    assert receipt['exit_code'] in (0, 1) and not receipt['timed_out']
    if receipt['exit_code']:
        assert 'Kernel has no declared NVTX operation range:' in (job / 'log.txt').read_text()
    worker_dir, work = job / 'worker/results', Path(spec['work'])
    result = json.loads((work / 'results/results.json').read_text())
    assert result['passed'] and result['GPU_UUID'] == launch['uuids'][0]
    assert len(launch['gpus']) == 1 and launch['gpus'] == [spec['gpu']]
    selected = metrics(spec['gpu'])
    groups = parse_raw((worker_dir / 'ranges.csv').read_text(), selected,
                       {case['name'] for case in result['cases']})
    with (worker_dir / 'native.csv').open() as stream:
        native_rows = list(csv.DictReader(stream))[1:]
    native = {row['ID']: row for row in native_rows}
    assert len(native) == len(native_rows) == sum(map(len, groups.values()))
    for kernels in groups.values():
        for row in kernels:
            original = native[row['id']]
            # Default raw export shortens C++ template names; NVTX export keeps
            # the namespace and template argument types. Compare their values.
            kernel = row['kernel'].replace('marlin::Marlin<', 'Marlin<')
            for kind in ('long', 'int', 'bool'):
                kernel = kernel.replace('(' + kind + ')', '')
            assert original['Kernel Name'] == kernel
            assert original['CC'] == ('12.0' if spec['gpu'] == 0 else '8.9')
            for metric in selected:
                assert float(original[metric].replace(',', '')) == row['metrics'][metric]
    output.mkdir(parents=True, exist_ok=False)
    temporary = output / 'tmp'
    temporary.mkdir()
    temporary.chmod(0o1777)
    command = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc', '--network=none',
        '--read-only', '--cap-drop=ALL', '--cpus=1', '--memory=4g', '--pids-limit=64',
        '--cpuset-cpus=' + str(min(os.sched_getaffinity(0))), '-e', 'NVIDIA_VISIBLE_DEVICES=void',
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1',
        '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount', f'type=bind,src={temporary},dst=/tmp',
        '--mount', f'type=bind,src={work / "results"},dst=/inputs,readonly',
        '--mount', f'type=bind,src={spec["reference"]},dst=/reference,readonly',
        '--entrypoint=/usr/bin/python3', IMAGE, '/code/' + Path(__file__).name,
        '--worker', '--results=/inputs', '--reference=/reference']
    check = subprocess.run(command, capture_output=True, text=True, timeout=60)
    (output / 'numerical_command.json').write_text(json.dumps(dict(command=command,
        exit_code=check.returncode, stderr=check.stderr), indent=2) + '\n')
    (output / 'numerical_stdout.json').write_text(check.stdout)
    check.check_returncode()
    verified = json.loads(check.stdout)
    assert verified['passed'] and not verified['CUDA_initialized']
    operations = []
    for case in result['cases']:
        kernels = groups[case['name']]
        duration = sum(row['metrics'][selected[0]] for row in kernels)
        m, n, k = case['shape']
        byte_totals = {key: sum(row['metrics'][key] for row in kernels)
                       for key in selected if 'bytes' in key}
        weighted = {key: sum(row['metrics'][key] * row['metrics'][selected[0]]
                            for row in kernels) / duration for key in selected if '.pct' in key}
        read, write = byte_totals[selected[-3]], byte_totals[selected[-2]]
        operations.append(dict(name=case['name'], shape=case['shape'], kernels=len(kernels),
            kernel_active_ns=duration, dense_equivalent_FLOPs=2 * m * n * k,
            dense_equivalent_TFLOPs_per_kernel_second=2 * m * n * k / duration / 1e3,
            DRAM_GB_per_kernel_second=(read + write) / duration,
            bytes=byte_totals, time_weighted_percentages=weighted,
            replay_pass_counts=[row['replay_passes'] for row in kernels]))
    report = dict(passed=True, original_queue_exit_code=receipt['exit_code'],
        original_wrapper_failure_retained=receipt['exit_code'] != 0,
        GPU_wall_seconds=receipt['wall_seconds'], source_pins_verified=len(manifest['source_sha256']),
        GPU_UUID=result['GPU_UUID'], capability=result['capability'],
        operations=operations, numerical=verified,
        raw_report_sha256=sha(work / 'counters.ncu-rep'),
        raw_csv_sha256={name: sha(worker_dir / name) for name in ('native.csv', 'ranges.csv')},
        scope='Independent CPU byte/FP64/CSV closure of native operation capture. All GPU '
              'numerical assertions rederived at the64retained rows/all columns. Full-output '
              'finite/word equality remain GPU-worker-reported. Cold-cache multi-pass serialized '
              'NCU times exclude launch gaps and may use different clocks per call. Tensor '
              'activity, occupancy and kernel-equivalent rates do not establish useful MFU, '
              'a physical hardware ceiling, serving bandwidth/power or task quality.')
    (output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(passed=True, operations=len(operations),
                         kernels=sum(row['kernels'] for row in operations))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--job', type=Path)
    parser.add_argument('--results', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.worker:
        numerical(args.results, args.reference)
    else:
        audit(args.job, args.output)
