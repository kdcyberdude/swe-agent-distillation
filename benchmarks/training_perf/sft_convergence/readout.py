"""Closed default-cohort curves and paired held-out conversation bootstrap."""
import argparse
import csv
import json
import math
from pathlib import Path
import random

from protocol import sha, write


def counter_bounds(samples, start, end):
    if end <= start:
        raise ValueError('Energy interval must be positive')
    before = [row for row in samples if row[0] <= start]
    after = [row for row in samples if row[0] >= end]
    inside = [row for row in samples if start <= row[0] <= end]
    if not before or not after or len(inside) < 2:
        raise ValueError('Cumulative board energy does not bracket the worker interval')
    outer = [before[-1], *inside, after[0]]
    if any(b[0]-a[0] > 2 or b[1] < a[1] for a, b in zip(outer, outer[1:])):
        raise ValueError('Cumulative board counter gap or reset')
    return dict(lower_joules=(inside[-1][1]-inside[0][1])/1000,
                upper_joules=(after[0][1]-before[-1][1])/1000)


def energy(job, worker, end=None):
    samples = {uuid: [] for uuid in worker['gpu_uuids']}
    normalized = {uuid.lower().removeprefix('gpu-'): uuid for uuid in samples}
    with (Path(job) / 'worker/telemetry.csv').open() as stream:
        for row in csv.DictReader(stream):
            uuid = normalized.get(row['uuid'].lower().removeprefix('gpu-'))
            if uuid is not None and row['energy_millijoules']:
                samples[uuid].append((float(row['monotonic_seconds']), float(row['energy_millijoules'])))
    stop = worker['worker_end_monotonic'] if end is None else end
    devices = {uuid: counter_bounds(rows, worker['worker_start_monotonic'], stop) for uuid, rows in samples.items()}
    return dict(lower_joules=sum(row['lower_joules'] for row in devices.values()),
                upper_joules=sum(row['upper_joules'] for row in devices.values()), devices=devices,
                scope='Six GPU boards over the full worker, including framework/model loading, training, '
                      'checkpoint export and evaluation. Queue wait, Docker creation, CPU/RAM/PSU energy excluded.')


def sum_energy(records):
    return {key: sum(row[key] for row in records) for key in ('lower_joules', 'upper_joules')}


def load_arm(jobs, minimum_seconds=900):
    if minimum_seconds not in (900, 7200):
        raise ValueError('Declare either the authorized15min screen or a separately admitted2h study')
    stages = []
    for job in jobs:
        job = Path(job)
        receipt = json.loads((job / 'receipt.json').read_text())
        controller = json.loads((job / 'worker/controller.json').read_text())
        worker = json.loads((job / 'worker/consumer/run/result.json').read_text())
        if receipt['exit_code'] != 0 or not controller['passed'] or not controller['closed'] or not worker['passed'] or not worker['closed']:
            raise ValueError('An arm contains a failed or unclosed stage: ' + str(job))
        if worker['effective_configuration']['max_steps'] != 10000 or worker.get('study_training_seconds', 7200) != minimum_seconds:
            raise ValueError('Study duration or shared10000-step horizon changed')
        stages.append(dict(job=str(job), receipt_sha256=sha(job / 'receipt.json'), result=worker,
                           energy=energy(job, worker), queue_wall_seconds=receipt['wall_seconds']))
    if not stages or stages[-1]['result']['training_seconds'] < minimum_seconds:
        raise ValueError('The complete declared training duration is required')
    first = stages[0]['result']
    if first['prior_training_seconds'] != 0:
        raise ValueError('The study must start from the common untrained adapter')
    for index, stage in enumerate(stages):
        result = stage['result']
        for key in ('train_corpus_sha256', 'validation_corpus_sha256', 'versions', 'device_map', 'gpu_uuids'):
            if result[key] != first[key]:
                raise ValueError('Stage changed the cohort: ' + key)
        if index and (not result.get('restored_state', {}).get('exact') or not result.get('all_cuda_rng_restored_exact')):
            raise ValueError('Fresh stage continuation state was not restored exactly')
        if index and (result['prior_training_seconds'] != stages[index-1]['result']['training_seconds']
                or result['steps'][0]['step'] != stages[index-1]['result']['steps'][-1]['step']+1):
            raise ValueError('Stage timing or optimizer update sequence is discontinuous')
    checkpoints = [row for stage in stages for row in stage['result']['checkpoints']]
    boundaries = [row['requested_boundary'] for row in checkpoints if row['requested_boundary'] is not None]
    if boundaries != list(range(600, minimum_seconds+1, 600)):
        raise ValueError('Every declared10min checkpoint must be retained')
    return dict(arm=first['arm'], stages=stages,
        evaluations=[row for stage in stages for row in stage['result']['evaluations']],
        updates=[row for stage in stages for row in stage['result']['steps']],
        training_inputs=[row for stage in stages for row in stage['result']['training_inputs']],
        whole_worker_seconds=sum(stage['result']['whole_worker_seconds'] for stage in stages))


def paired_quality(control, candidate, draws=10000):
    left = {row['source_index']: row for row in control['rows'] if row['target_tokens']}
    right = {row['source_index']: row for row in candidate['rows'] if row['target_tokens']}
    if left.keys() != right.keys() or len(left) < 128:
        raise ValueError('At least128 identical held-out conversations are required')
    rows = []
    for key in left:
        a, b = left[key], right[key]
        if a['target_tokens'] != b['target_tokens'] or not all(math.isfinite(x['nll_sum']) for x in (a, b)):
            raise ValueError('Held-out response masks or finite checks differ')
        rows.append((b['nll_sum'] - a['nll_sum'], a['target_tokens']))
    delta = sum(row[0] for row in rows) / sum(row[1] for row in rows)
    generator = random.Random(3407)
    samples = []
    for _ in range(draws):
        chosen = generator.choices(rows, k=len(rows))
        samples.append(sum(row[0] for row in chosen) / sum(row[1] for row in chosen))
    samples.sort()
    upper = samples[math.ceil(.95*draws)-1]
    return dict(passed=upper <= .01, candidate_minus_control_nll=delta,
        one_sided95_upper=upper, margin=.01, conversations=len(rows),
        resampling_unit='Complete paired conversation, target-token weighted',
        uncertainty_scope='Held-out conversation uncertainty for one training seed; not seed-level equivalence')


def compare(control, candidate):
    a, b = control['stages'][0]['result'], candidate['stages'][0]['result']
    for key in ('initial_adapter_sha256', 'train_corpus_sha256', 'validation_corpus_sha256', 'versions', 'gpu_uuids', 'quantization', 'actual_global_batch'):
        if a[key] != b[key]:
            raise ValueError('Arms differ on matched identity: ' + key)
    from optimized import device_map
    expected_map = {key: str(value) for key, value in device_map(dict(num_hidden_layers=60, hidden_size=5376)).items()}
    if b['device_map'] != expected_map:
        raise ValueError('Candidate did not use the declared fast-card text placement')
    excluded = {'output_dir', 'run_name', 'logging_dir'}
    if {k:v for k,v in a['effective_configuration'].items() if k not in excluded} != {
            k:v for k,v in b['effective_configuration'].items() if k not in excluded}:
        raise ValueError('Arms changed the effective training configuration')
    # The input stream and masks must agree through their common update range.
    common = min(len(control['training_inputs']), len(candidate['training_inputs']))
    if any(x['sha256'] != y['sha256'] for x, y in zip(control['training_inputs'][:common], candidate['training_inputs'][:common], strict=True)):
        raise ValueError('Arms consumed different shuffled input/mask streams')
    if any(arm['evaluations'][-1]['kind'] != 'qualification' for arm in (control, candidate)):
        raise ValueError('Separate final qualification conversations were not evaluated')
    for arm in (control, candidate):
        monitor_ids = {row['source_index'] for record in arm['evaluations'] if record['kind'] == 'monitor' for row in record['rows']}
        if monitor_ids & {row['source_index'] for row in arm['evaluations'][-1]['rows']}:
            raise ValueError('Final qualification overlaps periodic monitor examples')
    quality = paired_quality(control['evaluations'][-1], candidate['evaluations'][-1])
    curves = [[row for row in arm['evaluations'] if row['kind'] == 'monitor'] for arm in (control, candidate)]
    improved = [curve[-1]['response_nll'] < curve[0]['response_nll'] for curve in curves]
    new_updates = [sum(row['new_gradient_update'] for row in arm['updates']) for arm in (control, candidate)]
    matches = [(i, row) for i, stage in enumerate(candidate['stages']) for row in stage['result']['evaluations']
               if row['kind'] == 'matched_qualification' or row.get('matches_baseline_update')]
    if len(matches) != 1:
        raise ValueError('Exactly one candidate checkpoint at the baseline terminal update is required')
    index, matched = matches[0]
    if matched['step'] != control['updates'][-1]['step']:
        raise ValueError('The equivalent-quality checkpoint has a different update count')
    matched_quality = paired_quality(control['evaluations'][-1], matched)
    stage = candidate['stages'][index]
    matched_energy = sum_energy([*[s['energy'] for s in candidate['stages'][:index]],
        energy(stage['job'], stage['result'], matched['evaluation_end_monotonic'])])
    matched_seconds = sum(s['result']['whole_worker_seconds'] for s in candidate['stages'][:index]) + (
        matched['evaluation_end_monotonic'] - stage['result']['worker_start_monotonic'])
    report = dict(passed=quality['passed'] and matched_quality['passed'] and all(improved) and all(new_updates), quality=quality,
        matched_update_quality=matched_quality, baseline_terminal_update=matched['step'],
        candidate_seconds_to_baseline_update_and_quality=matched_seconds,
        candidate_energy_to_baseline_update_and_quality=matched_energy,
        baseline_energy=sum_energy([s['energy'] for s in control['stages']]),
        candidate_energy=sum_energy([s['energy'] for s in candidate['stages']]),
        energy_scope=control['stages'][0]['energy']['scope'],
        baseline_device_map=a['device_map'], candidate_device_map=b['device_map'],
        baseline_monitor_nll_improved=improved[0], candidate_monitor_nll_improved=improved[1],
        baseline_new_gradient_updates=new_updates[0], candidate_new_gradient_updates=new_updates[1],
        baseline_training_seconds=control['updates'][-1]['training_seconds'],
        candidate_training_seconds=candidate['updates'][-1]['training_seconds'],
        baseline_updates=control['updates'][-1]['step'], candidate_updates=candidate['updates'][-1]['step'],
        baseline_whole_worker_seconds=control['whole_worker_seconds'], candidate_whole_worker_seconds=candidate['whole_worker_seconds'],
        complete_update_rate_ratio=(len(candidate['updates'])/candidate['updates'][-1]['training_seconds']) /
            (len(control['updates'])/control['updates'][-1]['training_seconds']),
        verified_common_microbatches=common,
        baseline_supervised_tokens=sum(row['target_tokens'] for row in control['training_inputs']),
        candidate_supervised_tokens=sum(row['target_tokens'] for row in candidate['training_inputs']),
        baseline_curve=curves[0], candidate_curve=curves[1],
        study_training_seconds=a.get('study_training_seconds', 7200),
        scope='Matched default NF4 Kaggle notebook cohort with common10000-step horizon and the same six-card reservation. '
            'Baseline retains balanced placement; candidate places text on the three5090s and caches15 layer graphs. '
            'The natural32K QAT20% MFU result and broad multi-seed convergence remain separate.')
    from metrics import curves
    report['baseline_metrics'] = curves(control)
    report['candidate_metrics'] = curves(candidate)
    report['hardware_curves_complete'] = all(metrics['windows'] and all(
        row['all_six_counter_windows_covered'] for row in metrics['windows'])
        for metrics in (report['baseline_metrics'], report['candidate_metrics']))
    report['quality_passed'] = report['passed']
    report['passed'] = report['quality_passed'] and report['hardware_curves_complete']
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', nargs='+', required=True)
    parser.add_argument('--candidate', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=int, choices=(900, 7200), default=900)
    args = parser.parse_args()
    result = compare(load_arm(args.baseline, args.seconds), load_arm(args.candidate, args.seconds))
    write(args.output, result)
    raise SystemExit(0 if result['passed'] else 1)
