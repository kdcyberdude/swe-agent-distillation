"""Offline common-window curves; refuse missing/failed six-rank evidence."""
import argparse
import bisect
import csv
import importlib.util
import json
import math
from pathlib import Path

from common import SECONDS, sha, write

HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parent / 'references.json'


def overlap(start, end, low, high):
    return max(0., min(end, high) - max(start, low))


def event_work(events, low, high):
    # Uniform allocation across measured phase intervals is explicitly a curve
    # estimate. Whole-run totals and completed-update rates remain separate.
    return sum(e['useful_flops_estimate'] * overlap(e['start'], e['end'], low, high)
               / (e['end']-e['start']) for e in events if e['end'] > e['start'])


def integrate(rows, key, low, high):
    values = [(float(r['monotonic_seconds']), float(r[key])) for r in rows if r[key]]
    if len(values) < 2 or values[0][0] > low or values[-1][0] < high:
        raise ValueError('Telemetry does not bracket the common measurement window')
    energy, covered, gaps = 0., 0., []
    for (a, x), (b, y) in zip(values, values[1:]):
        width = overlap(a, b, low, high)
        if not width:
            continue
        if b-a > 1.:
            gaps.append(b-a)
        left, right = max(a, low), min(b, high)
        first = x + (y-x)*(left-a)/(b-a)
        last = x + (y-x)*(right-a)/(b-a)
        energy += .5*(first+last)*width
        covered += width
    if gaps or abs(covered-(high-low)) > 1e-5:
        raise ValueError('Telemetry has a missing interval or a gap above one second')
    return energy


def energy_delta(rows,low,high):
    values=[(float(r['monotonic_seconds']),int(r['energy_millijoules']))
        for r in rows if r.get('energy_millijoules')]
    if len(values)<2 or any(b<=a or y<x for (a,x),(b,y) in zip(values,values[1:])):
        raise ValueError('Cumulative energy counter missing, unordered or reset')
    times=[t for t,_ in values]
    brackets=[]
    def at(target):
        index=bisect.bisect_left(times,target)
        if index<len(values) and times[index]==target:
            brackets.append(0.)
            return values[index][1]
        if index==0 or index==len(values):
            raise ValueError('Cumulative energy does not bracket the measurement boundary')
        (a,x),(b,y)=values[index-1:index+1]
        if b-a>1.:
            raise ValueError('Cumulative energy boundary bracket exceeds one second')
        brackets.append(b-a)
        return x+(y-x)*(target-a)/(b-a)
    first,last=at(low),at(high)
    if last<=first:
        raise ValueError('Cumulative energy counter did not increase')
    return dict(energy_joules=(last-first)/1000.,
        energy_boundary_bracket_max_seconds=max(brackets))


def byte_window(records, low, high):
    spec = importlib.util.spec_from_file_location('byte_clock', HERE.parent / 'research/pm_byte_readout_v1.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    names = ['before_start', 'ready_after_observed_guard', 'after_stop']
    anchors = [r for r in records if r.get('type') == 'clock_anchor' and r['name'] in names]
    anchors = [{**r, 'name': 'ready_after_discarded_guard' if r['name']=='ready_after_observed_guard' else r['name']}
               for r in anchors]
    alignment = module.clock_envelope(anchors)
    lo = alignment['offset_min_cpu_minus_monotonic_ns']
    hi = alignment['offset_max_cpu_minus_monotonic_ns']
    final = [r for r in records if r.get('type') == 'finalization_end']
    if len(final) != 1 or not all(final[0].get(k) for k in
            ('counter_image_unchanged', 'all_metric_values_match_online', 'strict_final_intervals_valid')):
        raise ValueError('Byte counters lack successful finalization')
    samples = [r for r in records if r.get('type') == 'sample' and not r['discard_first']
               and r['start_cpu_ns']-hi >= int(low*1e9) and r['end_cpu_ns']-lo <= int(high*1e9)]
    duration = sum((r['end_cpu_ns']-r['start_cpu_ns'])/1e9 for r in samples)
    if not samples or duration < .99*(high-low):
        raise ValueError('Hardware byte coverage is below99%')
    totals = [sum(r['metric_values_bytes'][i] for r in samples) for i in range(5)]
    if not math.isclose(totals[0]+totals[1], totals[2], rel_tol=1e-9, abs_tol=1):
        raise ValueError('DRAM read+write does not equal total')
    return dict(dram_gb_s=totals[2]/duration/1e9, dram_read_gb_s=totals[0]/duration/1e9,
                dram_write_gb_s=totals[1]/duration/1e9, pcie_read_gb_s=totals[3]/duration/1e9,
                pcie_write_gb_s=totals[4]/duration/1e9, covered_seconds=duration)


def cycle_qualification(ranks,low,high):
    counts=[sum(low<=s['start'] and s['end']<=high for s in r['steps']) for r in ranks]
    return dict(complete_cycle_900_qualified=min(counts)>0,
        fully_contained_optimizer_cycles_per_rank=counts)


def analyze(job,require_complete_cycle=True,energy_counter=False):
    worker = Path(job) / 'worker'
    receipt = json.loads((Path(job) / 'receipt.json').read_text())
    controller = json.loads((worker / 'controller.json').read_text())
    if receipt['exit_code'] != 0 or not controller['passed'] or not controller['closed']:
        raise ValueError('A failed run cannot establish a900-second baseline')
    ranks = [json.loads((worker / 'consumer/run' / ('rank'+str(i)) / 'result.json').read_text()) for i in range(6)]
    if any(r['rank'] != i or not r['passed'] or not r['closed'] for i, r in enumerate(ranks)):
        raise ValueError('All six actual closed training ranks required')
    launch = json.loads((Path(job) / 'launch.json').read_text())
    if any(str(r['gpu_uuid']).lower().removeprefix('gpu-') != uuid.lower().removeprefix('gpu-')
           for r, uuid in zip(ranks, launch['uuids'], strict=True)):
        raise ValueError('Actual training ranks do not cover the six physical UUIDs')
    starts = {r['measurement_start'] for r in ranks}
    ends = {r['measurement_end'] for r in ranks}
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError('Ranks have different common windows')
    low, high = starts.pop(), ends.pop()
    if abs(high-low-SECONDS) > 1e-6:
        raise ValueError('Exactly900 seconds required')
    qualification=cycle_qualification(ranks,low,high)
    if require_complete_cycle and not qualification['complete_cycle_900_qualified']:
        raise ValueError('No complete post-warmup GRPO optimizer cycle inside the900-second measurement window')
    manifest = json.loads((Path(job) / 'job.json').read_text())
    reference_sha = manifest['source_sha256'][str(REFERENCES)]
    reference_snapshot = Path(job) / 'sources' / reference_sha
    if sha(reference_snapshot) != reference_sha:
        raise ValueError('Pinned GPU FLOP reference snapshot changed')
    refs = json.loads(reference_snapshot.read_text())
    capacity = sum(refs['gpus'][name]['dense_bf16_fp32_acc_tflops'] for name in refs['installed']['training_gpu_models']) * 1e12
    telemetry = list(csv.DictReader((worker / 'telemetry.csv').open()))
    counters = Path(controller['byte_counters']['output'])
    raw_bytes = [[json.loads(line) for line in (counters / ('gpu'+str(i)) / 'capture.jsonl').read_text().splitlines()]
                 for i in range(6)]
    events = [e for r in ranks for e in r['events']]
    report = dict(model=controller['name'], job=str(job), window_seconds=high-low,
                  measurement_start=low,measurement_end=high,
                  mfu_kind='architecture estimate; minute curves distribute estimated work uniformly across measured phase intervals',
                  training_quality_qualified=False, dense_bf16_capacity_tflops=capacity/1e12,
                  GPU_reference_sha256=reference_sha,
                  source_models=[r['model'] for r in ranks], dataset=ranks[0]['dataset'], windows=[])
    report.update(**qualification,
        power_method=('NVML cumulative energy delta; boundary interpolation brackets<=1s' if energy_counter
            else 'Sampled NVML board power trapezoids; every interval<=1s'),
        energy_counter_reference=('https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html'
            if energy_counter else None),
        phase_seconds_per_rank=[dict(rank=r['rank'],**{phase:sum(overlap(e['start'],e['end'],low,high)
            for e in r['events'] if e['phase']==phase) for phase in ('generation','learner')}) for r in ranks])
    report['sampled_power_gaps_per_gpu']=[]
    for uuid in launch['uuids']:
        readings=[float(r['monotonic_seconds']) for r in telemetry if r['uuid']==uuid and r['board_power_watts']]
        report['sampled_power_gaps_per_gpu'].append([dict(start=max(a,low),end=min(b,high),seconds=b-a)
            for a,b in zip(readings,readings[1:]) if b-a>1 and overlap(a,b,low,high)>0])
    for minute in range(15):
        a, b = low+minute*60, low+(minute+1)*60
        watts, bandwidth, gpu_rows = 0., 0., []
        for gpu, name in enumerate(refs['installed']['training_gpu_models']):
            # Canonical UUID order is recorded by the launch receipt.
            uuid = launch['uuids'][gpu]
            samples = [r for r in telemetry if r['uuid'] == uuid]
            energy=energy_delta(samples,a,b) if energy_counter else {}
            joules = energy['energy_joules'] if energy_counter else integrate(samples, 'board_power_watts', a, b)
            byte = byte_window(raw_bytes[gpu], a, b)
            watts += joules/60
            bandwidth += byte['dram_gb_s']
            gpu_rows.append(dict(gpu=gpu, model=name, board_watts=joules/60,
                energy_joules=joules,
                energy_boundary_bracket_max_seconds=energy.get('energy_boundary_bracket_max_seconds'),
                approximate_mfu_percent=100*event_work(ranks[gpu]['events'], a, b)
                    / (60*refs['gpus'][name]['dense_bf16_fp32_acc_tflops']*1e12), **byte))
        tokens = sum(e.get('completion_tokens', 0)*overlap(e['start'], e['end'], a, b)/(e['end']-e['start'])
                     for e in events if e['phase'] == 'generation' and e['end'] > e['start'])
        updates = sum(a <= s['end'] < b and s['useful_update'] for s in ranks[0]['steps'])
        optimizer_updates = sum(a <= s['end'] < b for s in ranks[0]['steps'])
        report['windows'].append(dict(minute=minute+1, approximate_mfu_percent=100*event_work(events, a, b)/(60*capacity),
            board_watts=watts, dram_gb_s=bandwidth, generated_tokens_per_second_estimate=tokens/60,
            useful_global_updates=updates,completed_global_optimizer_updates=optimizer_updates,per_gpu=gpu_rows))
    report['approximate_mfu_percent'] = 100*event_work(events, low, high)/(SECONDS*capacity)
    report['board_energy_joules'] = sum(w['board_watts']*60 for w in report['windows'])
    report['useful_global_updates'] = sum(w['useful_global_updates'] for w in report['windows'])
    report['completed_global_optimizer_updates'] = sum(w['completed_global_optimizer_updates'] for w in report['windows'])
    report['status']=('closed_900_seconds' if qualification['complete_cycle_900_qualified']
        else 'closed_900_seconds_partial_cycle; complete-cycle throughput unqualified')
    report['zero_advantage_learner_parts'] = sum(e['phase']=='learner' and not e.get('advantage_nonzero', False)
                                               for e in events if low <= e['start'] < high)
    report['board_energy_per_useful_update_joules'] = (report['board_energy_joules']/report['useful_global_updates']
                                                     if report['useful_global_updates'] else None)
    return report


def plot(reports, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), constrained_layout=True)
    for report in reports:
        x = [r['minute'] for r in report['windows']]
        for ax, key, label in zip(axes.flat,
                ('approximate_mfu_percent', 'dram_gb_s', 'board_watts', 'generated_tokens_per_second_estimate', 'completed_global_optimizer_updates'),
                ('MFU estimate (%)', 'Measured total DRAM (GB/s)', 'Total board power (W)', 'Rollout tokens/s estimate', 'Completed optimizer updates / minute')):
            ax.plot(x, [r[key] for r in report['windows']], marker='.', label=report['model'])
            ax.set(xlabel='Post-warmup minute', ylabel=label, xlim=(1, 15))
            ax.grid(alpha=.2)
        axes[2,1].plot(x,[sum(g['pcie_read_gb_s']+g['pcie_write_gb_s'] for g in r['per_gpu'])
                         for r in report['windows']],marker='.',label=report['model'])
    axes[2,1].set(xlabel='Post-warmup minute',ylabel='Measured total PCIe read + write (GB/s)',xlim=(1,15))
    axes[2,1].grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    title='Six GPUs0–5 · GRPO ·32K cap · rank32 · same LongBench-v2 cohort'
    if any(r.get('complete_cycle_900_qualified') is False for r in reports):
        title+='\nPartial cycle: complete-cycle throughput unqualified'
    fig.suptitle(title)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_devices(report, path):
    """Keep individual cards visible alongside the aggregate comparison."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    x = [row['minute'] for row in report['windows']]
    for gpu in range(6):
        rows = [row['per_gpu'][gpu] for row in report['windows']]
        for ax, key, label in zip(axes.flat,
                ('approximate_mfu_percent', 'dram_gb_s', 'board_watts', 'pcie_read_gb_s'),
                ('MFU estimate (%)', 'Measured DRAM (GB/s)', 'Board power (W)', 'Measured PCIe read (GB/s)')):
            ax.plot(x, [row[key] for row in rows], marker='.',
                    label='GPU'+str(gpu)+' '+rows[0]['model'])
            ax.set(xlabel='Post-warmup minute', ylabel=label, xlim=(1, 15))
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    title=report['model']+' · GRPO ·32K cap · rank32 · six actual ranks'
    if report.get('complete_cycle_900_qualified') is False:
        title+='\nPartial cycle: complete-cycle throughput unqualified'
    fig.suptitle(title)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('jobs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    reports = [analyze(job) for job in args.jobs]
    write(args.output.with_suffix('.json'), reports)
    plot(reports, args.output.with_suffix('.png'))
