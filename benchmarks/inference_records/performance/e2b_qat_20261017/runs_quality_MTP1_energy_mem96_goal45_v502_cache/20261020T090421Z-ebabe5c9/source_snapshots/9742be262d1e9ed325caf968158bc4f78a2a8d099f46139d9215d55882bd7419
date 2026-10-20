"""Compare closed QAT ADK runs without confusing short screens with milestones."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS


def step_work(directory, begin, end):
    files = sorted((directory / 'step_work').glob('*.jsonl'))
    if not files:
        return None
    windows = [dict(start=begin, end=end, lower=0, upper=0, prefill=0, samples=0)]
    windows += [dict(start=begin + i * 60, end=min(begin + (i + 1) * 60, end), lower=0, upper=0,
                     prefill=0, samples=0) for i in range(int((end - begin + 59) // 60))]
    headers, invalid = [], 0
    for path in files:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row['type'] == 'metadata':
                headers.append(row)
                continue
            left, right = row['start_ns'] / 1e9, row['end_ns'] / 1e9
            if not left <= right:
                raise ValueError('Reversed step interval')
            if left >= end or right <= begin:
                continue
            invalid += len(row['invalid_requests'])
            for w in windows:
                if left >= w['end'] or right <= w['start']:
                    continue
                w['upper'] += row['useful_matrix_flops']
                if left >= w['start'] and right <= w['end']:
                    w['lower'] += row['useful_matrix_flops']
                    w['prefill'] += row['uncached_prefill_tokens']
                    w['samples'] += row['sampled_tokens']
    peak = sum(BF16_FP32_ACCUM_TFLOPS) * 1e12
    rows = [dict(start_seconds=w['start'] - begin, seconds=w['end'] - w['start'],
                 lower_pct=100 * w['lower'] / ((w['end'] - w['start']) * peak),
                 upper_pct=100 * w['upper'] / ((w['end'] - w['start']) * peak)) for w in windows]
    return dict(valid=len(headers) == 6 and {r['rank'] for r in headers} == set(range(6))
                    and len({json.dumps(r['ledger'], sort_keys=True) for r in headers}) == 1
                    and len({r['source_sha256'] for r in headers}) == 1 and invalid == 0,
                invalid_requests=invalid, headers=headers, **rows[0], one_minute_MFU_bounds=rows[1:],
                uncached_prefill_tokens_per_wall_second=windows[0]['prefill'] / (end - begin),
                sampled_tokens_per_wall_second=windows[0]['samples'] / (end - begin),
                scope='Native logical query positions and actual sampled heads, including unfinished calls; '
                      'excludes padding, prefix hits, discarded cancelled steps and invalid/preempted work. '
                      'CPU intervals enclose complete GPU steps; boundary-crossing steps are bounded.')


def sustained_above(measurement, target):
    steps = measurement.get('step_work')
    if steps and (not steps['valid'] or steps['lower_pct'] > measurement['useful_BF16_reference_MFU_pct_upper']
                  or steps['upper_pct'] < measurement['useful_BF16_reference_MFU_pct_lower']):
        return False
    minutes = (steps or measurement).get('one_minute_MFU_bounds', [])
    lower = steps['lower_pct'] if steps else measurement['useful_BF16_reference_MFU_pct_lower']
    return bool(measurement['valid_600second_window']
        and measurement['seconds'] == 600
        and lower > target
        and len(minutes) == 10
        and all(row['start_seconds'] == i * 60 and row['seconds'] == 60
                and row['lower_pct'] > target for i, row in enumerate(minutes))
        and measurement.get('observed_completed_summaries', 0) > 0
        and measurement.get('observed_context_failures', 0) == 0)


def sustained_above_10(measurement):
    return sustained_above(measurement, 10)


def analyze(job):
    manifest, launch, receipt = [json.loads((job / name).read_text())
                                for name in ('job.json', 'launch.json', 'receipt.json')]
    if receipt['exit_code'] != 0 or receipt['timed_out'] or not receipt.get('finished_utc'):
        raise ValueError('Require a successfully closed queue job: ' + str(job))
    if manifest['source_sha256'] != launch['source_sha256'] or manifest['gpus'] != list(range(6)):
        raise ValueError('Source pins or six-GPU allocation do not match')
    for digest in manifest['source_sha256'].values():
        if hashlib.sha256((job / 'sources' / digest).read_bytes()).hexdigest() != digest:
            raise ValueError('Archived source hash mismatch')
    worker = job / 'worker'
    m = json.loads((worker / 'measurement.json').read_text())
    location = json.loads((worker / 'campaign_location.json').read_text())
    root = Path(location['directory'])
    summary = json.loads((root / 'summary.json').read_text())
    power = m['power_energy']
    bandwidth = m['hardware']['per_gpu']
    per_gpu = {gpu: {name: value['mean_GB_s'] for name, value in row['metrics'].items()
                     if name.startswith('DRAM')} for gpu, row in bandwidth.items()}
    row = dict(label=manifest['label'], workload=summary.get('workload', 'finite ADK task cohort'),
        seconds=m['seconds'], batch_per_gpu=m['selected_batches'][0],
        warmup_seconds=m.get('measurement_warmup_seconds', 0),
        actual_prompt_min=m['actual_prompt_min'], actual_prompt_max=m['actual_prompt_max'],
        uncached_prefill_tokens_per_wall_second=m.get('completed_uncached_prefill_tokens_per_wall_second'),
        generated_tokens_per_wall_second=m['completed_output_tokens_per_wall_second'],
        useful_BF16_reference_MFU_pct_lower=m['useful_BF16_reference_MFU_pct_lower'],
        useful_BF16_reference_MFU_pct_upper=m['useful_BF16_reference_MFU_pct_upper'],
        observed_step_MFU_pct_lower=(m.get('step_work') or {}).get('lower_pct'),
        observed_step_MFU_pct_upper=(m.get('step_work') or {}).get('upper_pct'),
        mean_board_watts=power['sum_mean_board_watts'], energy_joules=power['observed_power_integral_joules'],
        aggregate_DRAM_read_GB_s=sum(v.get('DRAM Read Bandwidth [Throughput %]', 0) for v in per_gpu.values()),
        aggregate_DRAM_write_GB_s=sum(v.get('DRAM Write Bandwidth [Throughput %]', 0) for v in per_gpu.values()),
        completed_summaries=m.get('observed_completed_summaries'),
        context_failures=m.get('observed_context_failures'),
        final_compaction_threshold=(m.get('compaction_state_after') or {}).get('threshold'),
        task_errors=m.get('observed_task_errors', summary['errors']), campaign_task_errors=summary['errors'],
        valid_600second_window=m['valid_600second_window'],
        sustained_above_10percent=sustained_above_10(m),
        sustained_above_50percent=sustained_above(m, 50),
        quality_qualified_above_50percent=False)
    return dict(metrics=row, run=str(root), per_gpu_DRAM_GB_s=per_gpu,
        one_minute_MFU_bounds=(m.get('step_work') or m).get('one_minute_MFU_bounds'),
        scope=m['scope'], source_pins_verified=len(manifest['source_sha256']),
        measurement_sha256=hashlib.sha256((worker / 'measurement.json').read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    results = [analyze(job) for job in args.jobs]
    args.output.write_text(json.dumps(results, indent=2) + '\n')
    with args.output.with_suffix('.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]['metrics']))
        writer.writeheader()
        writer.writerows(row['metrics'] for row in results)
    print(json.dumps([row['metrics'] for row in results], indent=2))
