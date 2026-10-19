"""Independent CPU numerical and counter closure for near32K attention."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

from inference_adk_qat_attention_probe import IMAGE, sha
from inference_adk_qat_attention_counters import KERNEL_PREFIXES, geometry
from inference_adk_qat_marlin_counters import metrics, parse_raw


def numerical(results, reference):
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    worker = json.loads((results / 'results.json').read_text())
    original = json.loads((reference / 'results.json').read_text())
    assert sha(reference / 'tail_FP64.safetensors') == original['tail_FP64_sha256']
    assert worker['original_tail_FP64_sha256'] == original['tail_FP64_sha256']
    assert sha(results / 'outputs.safetensors') == worker['outputs_sha256']
    saved = load_file(results / 'outputs.safetensors')
    oracle = load_file(reference / 'tail_FP64.safetensors')
    assert oracle['rows'].tolist() == list(range(31421, 31485))
    assert set(saved) == {case['name'] for case in worker['cases']}
    checks = []
    for case in worker['cases']:
        lengths, rows = geometry(case['contexts'], case['queries_per_context'])
        assert case['valid_lengths'] == lengths and case['original_query_rows'] == rows
        assert case['minimum_valid_KV_bytes_per_query_group'] == 4 * 512 * sum(lengths)
        expected = oracle['FP64'][torch.tensor(rows) - 31421]
        actual = saved[case['name']]
        assert actual.dtype == torch.bfloat16 and expected.dtype == torch.float64
        assert actual.shape == expected.shape == (len(rows), 4096)
        assert bool(torch.isfinite(actual).all()) and bool(torch.isfinite(expected).all())
        rms = float(expected.square().mean().sqrt())
        error = (actual.double() - expected).abs()
        floor = (expected.to(torch.bfloat16).double() - expected).abs()
        raw_rms = float(error.square().mean().sqrt()) / rms
        excess = float((error - floor).clamp_min(0).max()) / rms
        assert raw_rms <= .0078125 and excess <= .0625
        assert abs(raw_rms - case['error']['normalized_RMS_error']) < 1e-14
        assert abs(excess - case['error']['max_excess_over_reference_RMS']) < 1e-14
        assert case['full_finite'] and case['full_words_equal_unprofiled']
        pair = None
        if case['backend'] == 'query5_M32':
            native = saved[f'q5_c{case["contexts"]}_native']
            native_rms = float(native.double().square().mean().sqrt())
            pair = float((actual.double() - native.double()).square().mean().sqrt()) / native_rms
            assert pair <= .015625
            assert torch.equal(actual.view(torch.int16), native.view(torch.int16)) == case['native_M32_full_words_equal']
            assert abs(pair - case['candidate_to_native']['normalized_RMS_error']) < 1e-14
        checks.append(dict(name=case['name'], values=actual.numel(),
            normalized_RMS_error=raw_rms, max_excess_over_reference_RMS=excess,
            candidate_native_RMS=pair))
    assert len(checks) == 7 and worker['passed'] and not torch.cuda.is_initialized()
    print(json.dumps(dict(passed=True, CUDA_initialized=False, checks=checks,
        outputs_sha256=sha(results / 'outputs.safetensors'),
        original_tail_FP64_sha256=sha(reference / 'tail_FP64.safetensors'))))


def audit(job, output):
    manifest = json.loads((job / 'job.json').read_text())
    receipt = json.loads((job / 'receipt.json').read_text())
    launch = json.loads((job / 'launch.json').read_text())
    spec = json.loads(Path(manifest['command'][3]).read_text())
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    assert sha(job / 'job.json') == launch['job_sha256']
    for digest in manifest['source_sha256'].values():
        assert sha(job / 'sources' / digest) == digest
    work = Path(spec['work'])
    worker_dir = job / 'worker/results'
    result = json.loads((work / 'results/results.json').read_text())
    assert result['passed'] and result['GPU_UUID'] == launch['uuids'][0]
    assert launch['gpus'] == [spec['gpu']]
    selected = metrics(spec['gpu'])
    groups = parse_raw((worker_dir / 'ranges.csv').read_text(), selected,
        {case['name'] for case in result['cases']}, KERNEL_PREFIXES)
    with (worker_dir / 'native.csv').open() as stream:
        native_rows = list(csv.DictReader(stream))[1:]
    native = {row['ID']: row for row in native_rows}
    assert len(native) == len(native_rows) == sum(map(len, groups.values()))
    for kernels in groups.values():
        for row in kernels:
            old = native[row['id']]
            assert old['Kernel Name'] == row['kernel']
            assert old['CC'] == ('12.0' if spec['gpu'] == 0 else '8.9')
            assert all(float(old[key].replace(',', '')) == row['metrics'][key] for key in selected)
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
    checked = subprocess.run(command, capture_output=True, text=True, timeout=60)
    (output / 'numerical_command.json').write_text(json.dumps(dict(command=command,
        exit_code=checked.returncode, stderr=checked.stderr), indent=2) + '\n')
    (output / 'numerical_stdout.json').write_text(checked.stdout)
    checked.check_returncode()
    numerical_result = json.loads(checked.stdout)
    assert numerical_result['passed'] and not numerical_result['CUDA_initialized']
    operations = []
    for case in result['cases']:
        kernels = groups[case['name']]
        duration = sum(row['metrics'][selected[0]] for row in kernels)
        byte_totals = {key: sum(row['metrics'][key] for row in kernels)
                       for key in selected if 'bytes' in key}
        weighted = {key: sum(row['metrics'][key] * row['metrics'][selected[0]]
                            for row in kernels) / duration for key in selected if '.pct' in key}
        ideal = case['minimum_valid_KV_bytes_per_query_group']
        operations.append(dict(name=case['name'], contexts=case['contexts'],
            queries_per_context=case['queries_per_context'], kernels=len(kernels),
            kernel_active_ns=duration, bytes=byte_totals,
            minimum_valid_KV_bytes_per_query_group=ideal,
            DRAM_read_bytes_over_ideal=byte_totals[selected[-3]] / ideal,
            L2_request_bytes_over_ideal=byte_totals['lts__t_bytes.sum'] / ideal,
            DRAM_read_GB_per_kernel_second=byte_totals[selected[-3]] / duration,
            time_weighted_percentages=weighted,
            replay_pass_counts=[row['replay_passes'] for row in kernels]))
    report = dict(passed=True, GPU_UUID=result['GPU_UUID'], capability=result['capability'],
        GPU_wall_seconds=receipt['wall_seconds'], source_pins_verified=len(manifest['source_sha256']),
        operations=operations, numerical=numerical_result,
        raw_report_sha256=sha(work / 'counters.ncu-rep'),
        raw_csv_sha256={name: sha(worker_dir / name) for name in ('native.csv', 'ranges.csv')},
        scope='Independent CPU original-source/FP64/raw-counter closure. Every represented '
              'output row and column is checked; physically repeated contexts share original '
              'Q/K/V values. Counter times are cold-cache serialized multi-pass diagnostics, '
              'exclude serving waits and use uncontrolled clocks. Ideal KV byte floor excludes '
              'query/output, padding, scratch and page tables. DRAM/L2 ratios and pipe activity '
              'do not establish whole-model hardware limits, useful MFU, power or task quality.')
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
