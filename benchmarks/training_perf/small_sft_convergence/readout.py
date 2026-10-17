"""Closed15-minute SFT loss, data, useful MFU, byte counters and board energy."""
import csv
import json
import math
from pathlib import Path
import random
import sys

from protocol import sha, write


def energy_bounds(rows, start, end):
    if end <= start:
        raise ValueError('Nonpositive energy interval')
    before = [r for r in rows if r['energy_after_monotonic'] <= start]
    after = [r for r in rows if r['energy_before_monotonic'] >= end]
    inner = [r for r in rows if r['energy_before_monotonic'] >= start and r['energy_after_monotonic'] <= end]
    if not before or not after or len(inner) < 2:
        raise ValueError('Energy queries do not bracket the interval')
    selected = [before[-1], *inner, after[0]]
    if any(b['energy_before_monotonic']-a['energy_after_monotonic'] > 2
           or b['energy_millijoules'] < a['energy_millijoules'] for a,b in zip(selected,selected[1:])):
        raise ValueError('Energy counter reset or capture gap')
    return dict(lower_joules=(inner[-1]['energy_millijoules']-inner[0]['energy_millijoules'])/1000,
        upper_joules=(after[0]['energy_millijoules']-before[-1]['energy_millijoules'])/1000)


def work_bounds(steps, inputs, start, end, peak):
    by_step = {}
    for row in inputs:
        by_step[row['step']+1] = by_step.get(row['step']+1, 0)+row['useful_matrix_flops_estimate']
    inside = [r for r in steps if r['start_monotonic'] >= start and r['end_monotonic'] <= end]
    overlap = [r for r in steps if r['end_monotonic'] > start and r['start_monotonic'] < end]
    lower = sum(by_step[r['step']] for r in inside)
    upper = sum(by_step[r['step']] for r in overlap)
    denominator = (end-start)*peak*1e12
    return dict(lower_flops=lower, upper_flops=upper, lower_pct=100*lower/denominator,
                upper_pct=100*upper/denominator, nominal_peak_tflops=peak)


def byte_bounds(samples, alignment, start, end):
    low, high = (alignment[k] for k in ('offset_min_cpu_minus_monotonic_ns', 'offset_max_cpu_minus_monotonic_ns'))
    start, end = round(start*1e9), round(end*1e9)
    inside = [r for r in samples[1:] if r['start_cpu_ns']-high >= start and r['end_cpu_ns']-low <= end]
    outer = [r for r in samples[1:] if r['end_cpu_ns']-low > start and r['start_cpu_ns']-high < end]
    if not inside or not outer or outer[0]['start_cpu_ns']-low > start or outer[-1]['end_cpu_ns']-high < end:
        raise ValueError('Actual byte samples do not enclose the requested window')
    if any(b['start_cpu_ns'] != a['end_cpu_ns'] for a,b in zip(outer,outer[1:])):
        raise ValueError('Counter gap within the requested window')
    lower = [math.fsum(r['metric_values_bytes'][i] for r in inside) for i in range(5)]
    upper = [math.fsum(r['metric_values_bytes'][i] for r in outer) for i in range(5)]
    return dict(lower_bytes=lower, upper_bytes=upper,
        dram_lower_gb_s=lower[2]/(end-start), dram_upper_gb_s=upper[2]/(end-start),
        pcie_lower_gb_s=(lower[3]+lower[4])/(end-start), pcie_upper_gb_s=(upper[3]+upper[4])/(end-start),
        covered_samples=len(inside), possible_boundary_samples=len(outer)-len(inside))


def paired_quality(control, candidate, draws=10000):
    left = {r['source_index']: r for r in control['rows'] if r['target_tokens']}
    right = {r['source_index']: r for r in candidate['rows'] if r['target_tokens']}
    if left.keys() != right.keys() or len(left) < 128:
        raise ValueError('At least128 paired final conversations required')
    pairs = []
    for key, a in left.items():
        b = right[key]
        if a['target_tokens'] != b['target_tokens']:
            raise ValueError('Final response masks differ')
        pairs.append((b['nll_sum']-a['nll_sum'], a['target_tokens']))
    rng = random.Random(3407)
    bootstrap = []
    for _ in range(draws):
        rows = rng.choices(pairs, k=len(pairs))
        bootstrap.append(sum(r[0] for r in rows)/sum(r[1] for r in rows))
    bootstrap.sort()
    upper = bootstrap[math.ceil(.95*draws)-1]
    return dict(candidate_minus_baseline_nll=sum(r[0] for r in pairs)/sum(r[1] for r in pairs),
        one_sided95_upper=upper, margin=.01, noninferior=upper <= .01, conversations=len(pairs),
        scope='Complete-conversation paired bootstrap; one training seed, pilot quality only')


def load(job):
    job = Path(job)
    receipt = json.loads((job/'receipt.json').read_text())
    controller = json.loads((job/'worker/controller.json').read_text())
    result = json.loads((job/'worker/consumer/run/result.json').read_text())
    if receipt['exit_code'] != 0 or not controller['passed'] or not result['passed'] or not result['closed']:
        raise ValueError('Failed or unclosed training stage: '+str(job))
    if result['training_seconds'] < 900 or result['effective_configuration']['max_steps'] != 10000:
        raise ValueError('A short screen is not a15-minute run')
    manifest = json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values():
        if sha(job/'sources'/digest) != digest:
            raise ValueError('Archived source changed')
    with (job/'worker/telemetry.csv').open() as stream:
        telemetry = [{k: v if k == 'uuid' else float(v) for k,v in r.items()} for r in csv.DictReader(stream)]
    normalize = lambda value: value.lower().removeprefix('gpu-')
    samples = {normalize(u): [r for r in telemetry if normalize(r['uuid']) == normalize(u)]
               for u in result['reserved_gpu_uuids']}
    active = normalize(result['gpu_uuids'][0])
    result['whole_worker_energy'] = {u: energy_bounds(rows, result['worker_start_monotonic'], result['worker_end_monotonic'])
                                   for u,rows in samples.items()}
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'research'))
    import pm_pcie_calibration_readout_v1 as five
    import sft_pm_prefix_readout_v5 as strict
    windows = []
    for interval in result['training_intervals']:
        path = job/'worker/pm'/('block'+str(interval['block']))/'gpu1'
        records = [json.loads(line) for line in (path/'capture.jsonl').read_text().splitlines()]
        raw = five.validate_raw_five(records)
        strict.capture_integrity(five.projected_dram(records))
        alignment = strict.clock_alignment(records)
        if sha(path/'counter-image-before-final.bin') != sha(path/'counter-image.bin'):
            raise ValueError('PM stopped counter image changed')
        metrics = [r for r in records if r['type'] == 'metric']
        if len(metrics) != 5 or any(r['scope'] != 'device' or r['unit'] != 'byte' for r in metrics):
            raise ValueError('Actual device byte-counter metadata required')
        begin, stop = interval['start_monotonic'], interval['end_monotonic']
        starts = [begin+60*i for i in range(math.ceil((stop-begin)/60))]
        if len(starts) > 1 and stop-starts[-1] < 1:
            starts.pop()  # Merge a tiny tail; preserve every training second.
        for i,start in enumerate(starts):
            end = starts[i+1] if i+1 < len(starts) else stop
            energies = {u: energy_bounds(rows,start,end) for u,rows in samples.items()}
            power = [r['board_power_watts'] for r in samples[active] if start <= r['monotonic_seconds'] <= end]
            row = dict(training_seconds=interval['prior_training_seconds']+end-begin,
                start_monotonic=start, end_monotonic=end, seconds=end-start,
                active_mfu=work_bounds(result['steps'],result['training_inputs'],start,end,
                    result['arithmetic']['active_dense_bf16_tflops']),
                reserved_mfu=work_bounds(result['steps'],result['training_inputs'],start,end,
                    result['arithmetic']['reserved_dense_bf16_tflops']),
                bandwidth=byte_bounds(raw,alignment,start,end), board_energy=energies,
                sampled_active_power_watts=sum(power)/len(power))
            windows.append(row)
    result['windows'] = windows
    return result


def compare(a, b):
    for key in ('initial_adapter_sha256','train_corpus_sha256','validation_corpus_sha256','gpu_uuids',
                'reserved_gpu_uuids','versions','actual_global_batch','trainable_inventory','arithmetic'):
        if a[key] != b[key]:
            raise ValueError('Arms differ on matched identity: '+key)
    ignored = {'output_dir','logging_dir','run_name'}
    if {k:v for k,v in a['effective_configuration'].items() if k not in ignored} != {
            k:v for k,v in b['effective_configuration'].items() if k not in ignored}:
        raise ValueError('Effective training settings differ')
    common = min(len(a['training_inputs']),len(b['training_inputs']))
    if not common or any(x['sha256'] != y['sha256'] for x,y in zip(a['training_inputs'][:common],b['training_inputs'][:common])):
        raise ValueError('Shuffled training input/mask stream differs')
    quality = paired_quality(a['evaluations'][-1],b['evaluations'][-1])
    matched = [r for r in b['evaluations'] if r['kind'] == 'matched_qualification'
               or r.get('matches_baseline_update')]
    matched_quality = paired_quality(a['evaluations'][-1],matched[0]) if matched else None
    for arm in (a,b):
        monitor = [r for r in arm['evaluations'] if r['kind'] == 'monitor']
        if arm['evaluations'][-1]['kind'] != 'qualification' or len(monitor) != 3:
            raise ValueError('Initial,10min,15min monitor and separate final evaluation required')
        if {r['source_index'] for e in monitor for r in e['rows']} & {r['source_index'] for r in arm['evaluations'][-1]['rows']}:
            raise ValueError('Final qualification overlaps monitor examples')
    improvements = [arm['evaluations'][-2]['response_nll'] < arm['evaluations'][0]['response_nll'] for arm in (a,b)]
    genuine = [sum(r['new_gradient_update'] for r in arm['steps']) for arm in (a,b)]
    summaries = {}
    for name,arm in (('baseline',a),('candidate',b)):
        work = sum(r['useful_matrix_flops_estimate'] for r in arm['training_inputs'])
        seconds = arm['training_seconds']
        active = arm['gpu_uuids'][0].lower().removeprefix('gpu-')
        summaries[name] = dict(training_seconds=seconds,updates=len(arm['steps']),
            updates_per_second=len(arm['steps'])/seconds,
            input_tokens=sum(r['input_tokens'] for r in arm['training_inputs']),
            supervised_tokens=sum(r['target_tokens'] for r in arm['training_inputs']),
            useful_matrix_flops=work,
            average_useful_active_mfu_pct=100*work/(seconds*arm['arithmetic']['active_dense_bf16_tflops']*1e12),
            average_useful_reserved_mfu_pct=100*work/(seconds*arm['arithmetic']['reserved_dense_bf16_tflops']*1e12),
            whole_worker_active_energy=arm['whole_worker_energy'][active],
            whole_worker_reserved_energy={key:sum(r[key] for r in arm['whole_worker_energy'].values())
                                          for key in ('lower_joules','upper_joules')},
            initial_monitor_nll=arm['evaluations'][0]['response_nll'],
            final_monitor_nll=arm['evaluations'][-2]['response_nll'],
            final_qualification_nll=arm['evaluations'][-1]['response_nll'])
    return dict(schema='small_notebook_sft15_v1', baseline=a, candidate=b, quality=quality,
        summary=summaries,
        update_rate_ratio=summaries['candidate']['updates_per_second']/summaries['baseline']['updates_per_second'],
        matched_update_quality=matched_quality,
        both_monitor_nll_improved=all(improvements), genuine_updates=genuine,
        pilot_quality_passed=quality['noninferior'] and all(improvements) and all(genuine),
        scope='15min per arm only; instrumented single-GPU notebook pilot. '
              'Long-run quality, seed robustness and the six-GPU32K MFU result are separate.')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write(args.output, compare(load(args.baseline),load(args.candidate)))
