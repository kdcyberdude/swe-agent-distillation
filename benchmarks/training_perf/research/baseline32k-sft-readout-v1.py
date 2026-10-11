"""CPU-only useful-work, genuine-update and strictly covered byte-counter readout."""
import argparse
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pm_pcie_calibration_readout_v1 as five
import sft_pm_prefix_readout_v5 as strict
from pm_byte_readout_v1 import sha


def read(path):
    return json.loads(Path(path).read_text())


def analyze(job):
    job = Path(job).resolve()
    recipe, launch, receipt = [read(job / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    assert recipe['gpus'] == launch['gpus'] == list(range(6))
    assert launch['job_sha256'] == sha(job / 'job.json')
    assert recipe['source_sha256'] == launch['source_sha256']
    for name, digest in recipe['source_sha256'].items():
        assert sha(job / 'sources' / digest) == digest, name
    worker = job / 'worker'
    result, controller = read(worker / 'result.json'), read(worker / 'summary.json')
    ranks = result['per_rank']
    assert len(ranks) == 6 and {rank['rank'] for rank in ranks} == set(range(6))
    ranks.sort(key=lambda rank: rank['rank'])
    for rank in ranks:
        assert rank['rows'] == read(worker / f"rank{rank['rank']}.json")['rows']
    count = result['measured_loop']['updates']
    assert count >= 2 and result['measured_loop']['seconds'] >= 600
    model = result['model']
    assert model in ('e2b','31b')
    fixture = HERE / f'e2b-sft-32k-context-resume-20261011-long-{model}-v1.json'
    assert result['inputs_sha256'] == recipe['source_sha256'][str(fixture)]
    period = 10000000 if model == 'e2b' else 20000000

    assert result['activation_storage'] == 'gpu' and result['trajectory'] is True
    for rank in ranks:
        rows = rank['rows']
        assert len(rows) == count + 1 and rows[0]['warmup']
        assert [row['optimizer_step'] for row in rows[1:]] == list(range(1, count + 1))
        assert all(math.isfinite(row['adapter_grad_norm']) and row['adapter_grad_norm'] > 0 for row in rows)
        assert all(row['nonzero_lora_a_gradient_count'] > 0 for row in rows[2:])
        assert rows[-1]['stop_monotonic_seconds'] - rows[1]['start_monotonic_seconds'] >= 600
    work = sum(rank['arithmetic']['useful_model_training_flops_estimate'] for rank in ranks)
    seconds = max(rank['rows'][-1]['stop_monotonic_seconds'] for rank in ranks) - min(rank['rows'][1]['start_monotonic_seconds'] for rank in ranks)
    start_ns = math.ceil(max(rank['rows'][1]['start_monotonic_seconds'] for rank in ranks) * 1e9)
    stop_ns = math.floor(min(rank['rows'][-1]['stop_monotonic_seconds'] for rank in ranks) * 1e9)
    points = []
    for index in range(1, count + 1):
        rows = [rank['rows'][index] for rank in ranks]
        elapsed = max(r['stop_monotonic_seconds'] for r in rows) - min(r['start_monotonic_seconds'] for r in rows)
        points.append(dict(at_utc=max(r['ended_utc'] for r in rows), started_utc=min(r['started_utc'] for r in rows), update=index, seconds=elapsed,
            mfu_pct=100 * work / elapsed / 1124.1e12,
            input_tokens_per_second=sum(r['input_tokens'] for r in rows) / elapsed,
            board_joules=sum(r['energy']['joules'] for r in rows),
            phase_seconds_by_gpu=[{k: v for k, v in row.items() if k.endswith('_seconds')} for row in rows]))
    report = dict(schema='baseline32k_SFT_readout_v1', recipe='small_sft' if model=='e2b' else 'large_sft', label=job.name,
        operational_training_complete=True, productive_seconds=seconds, updates=count,
        context_cap=32768, actual_tokens=[32140,32101,32212,32142,32078,32157],
        useful_flops_per_update=work, dense_BF16_reference_TF_s=1124.1,
        average_useful_mfu_pct=100 * count * work / seconds / 1124.1e12,
        input_tokens_per_second=sum(p['input_tokens_per_second']*p['seconds'] for p in points)/seconds,
        board_joules=result['measured_loop']['joules'],
        mean_board_watts=result['measured_loop']['joules']/seconds,
        board_energy_scope='Sum of per-rank board counters over slightly different loop endpoints. Excludes CPU/RAM/PSU. Common-boundary energy unknown.',
        numerical_qualified=False, pilot_quality_qualified=False, broader_quality_qualified=False,
        timing_scope=('Profiled nativeSDPA operational baseline with resident frozen MLP chunk checkpoints.' if model=='e2b' else 'Profiled resident native W4/BF16-forward, represented BF16 input VJP, FP32 tiled attention and original masked selected head. Original group checkpoints, native norm storage and unused-KV retirement; FP32 common clip norm.')+' Includes validation, Adam, direct GPU gradient reduction and inter-update waits. Separate reset warmup. Counter overhead unknown.',
        points=points, counters=[], counter_errors=[], full_loop_bandwidth=None,
        queue_exit_code=receipt['exit_code'], controller_passed=controller.get('passed', False))
    for gpu in range(6):
        directory = worker / 'pm' / f'gpu{gpu}'
        try:
            records = [json.loads(line) for line in (directory / 'capture.jsonl').read_text().splitlines()]
            samples = five.validate_raw_five(records)
            strict.capture_integrity(five.projected_dram(records))
            alignment = strict.clock_alignment(records)
            assert sha(directory / 'counter-image-before-final.bin') == sha(directory / 'counter-image.bin')
            target = next(row for row in records if row['type'] == 'target')
            assert target['physical_index'] == gpu and target['uuid'] == result['uuids'][gpu]
            assert target['period_ns'] == period
            low, high = alignment['offset_min_cpu_minus_monotonic_ns'], alignment['offset_max_cpu_minus_monotonic_ns']
            windows = [(start_ns, stop_ns, None)]
            windows += [(math.ceil(max(rank['rows'][i]['start_monotonic_seconds'] for rank in ranks)*1e9),
                         math.floor(min(rank['rows'][i]['stop_monotonic_seconds'] for rank in ranks)*1e9), i) for i in range(1,count+1)]
            observations = []
            for start, stop, update in windows:
                selected = [s for s in samples[1:] if s['start_cpu_ns']-high >= start and s['end_cpu_ns']-low <= stop]
                covered = sum(s['end_cpu_ns']-s['start_cpu_ns'] for s in selected)
                assert selected and covered > 0
                assert all(b['start_cpu_ns'] == a['end_cpu_ns'] for a,b in zip(selected,selected[1:]))
                counts = [math.fsum(s['metric_values_bytes'][k] for s in selected) for k in range(5)]
                observations.append(dict(update=update, covered_seconds=covered/1e9, scope_seconds=(stop-start)/1e9,
                    coverage_pct=100*covered/(stop-start), dram_GB_s=counts[2]/covered,
                    pcie_read_GB_s=counts[3]/covered, pcie_write_GB_s=counts[4]/covered,
                    actual_counter_bytes=counts))
            alignment_summary = {key:value for key,value in alignment.items() if key != 'anchor_offset_bounds_ns'}
            alignment_summary['anchors_checked'] = len(alignment['anchor_offset_bounds_ns'])
            report['counters'].append(dict(gpu=gpu, observations=observations, clock_alignment=alignment_summary,
                evidence=str(directory/'capture.jsonl'), scope='Device-wide actual counters over certainly-contained complete samples, including observed graphics. PCIe endpoints, not per-cable payload or protocol overhead. Uncovered bytes remain unknown.'))
        except (AssertionError, ValueError, OSError, KeyError, StopIteration) as error:
            report['counter_errors'].append(dict(gpu=gpu, error=str(error) or type(error).__name__))
    report['counter_allocation_complete'] = len(report['counters']) == 6
    if report['counter_allocation_complete']:
        duration = (stop_ns-start_ns)/1e9
        total_bytes = sum(device['observations'][0]['actual_counter_bytes'][2] for device in report['counters'])
        report['whole_loop_DRAM_lower_bound_GB_s'] = total_bytes/duration/1e9
        report['whole_loop_DRAM_lower_bound_reference_pct'] = 100*total_bytes/duration/8400e9
        for column,direction in ((3,'read'),(4,'write')):
            retained = sum(device['observations'][0]['actual_counter_bytes'][column] for device in report['counters'])
            report[f'whole_loop_PCIe_{direction}_lower_bound_GB_s'] = retained/duration/1e9
            report[f'whole_loop_PCIe_{direction}_lower_bound_reference_pct'] = 100*retained/duration/(6*31.5076923077e9)
        report['minimum_whole_loop_counter_coverage_pct'] = min(device['observations'][0]['coverage_pct'] for device in report['counters'])

        report['aggregate_bandwidth_scope'] = 'Lower bound using retained bytes divided by the common full loop interval. Per-device sample endpoints differ; missing edge bytes prevent an exact whole-loop average.'
    report['evidence_sha256'] = {str(path): sha(path) for path in [job/'job.json',job/'launch.json',job/'receipt.json',worker/'result.json',worker/'summary.json',*list(worker.glob('rank*.json'))]}
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    report = analyze(a.job)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('updates','productive_seconds','average_useful_mfu_pct','counter_allocation_complete','counter_errors')}))
