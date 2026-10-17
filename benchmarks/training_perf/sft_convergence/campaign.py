"""Local bounded successors for the authorized baseline-first SFT study.

Never restart a failed/completed job. Every GPU stage enters the exclusive queue;
queue waits remain quiet and have no competing GPU contexts.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from prepare import ARTIFACTS, HERE, ROOT, prepare
from protocol import sha, write

sys.path.insert(0, str(HERE.parent))
import gpu_queue

QUEUE = ROOT / 'benchmarks/results/training_perf/gpu_queue'


def closed(label):
    job = QUEUE / 'jobs' / label
    while not (job / 'receipt.json').exists():
        time.sleep(5)
    receipt = json.loads((job / 'receipt.json').read_text())
    record = job / 'worker/consumer/run/result.json'
    if receipt['exit_code'] != 0 or not record.exists():
        raise RuntimeError('Retained failed stage requires repair: ' + label)
    result = json.loads(record.read_text())
    if not result['passed'] or not result['closed']:
        raise RuntimeError('Stage is unqualified: ' + label + ': ' + str(result.get('error')))
    return job, result


def host_checkpoint(job, path):
    return job / 'worker/consumer' / Path(path).relative_to('/output')


def admit(label, arm='unsloth', seconds=3600, pilot_steps=0, resume=None, prior=0., initial=None, match_step=None, capacity=False, study_seconds=900):
    if (QUEUE / 'jobs' / label).exists():
        return label
    directory = prepare(label, arm, seconds, pilot_steps, str(resume) if resume else None, prior,
                        str(initial) if initial else None, match_step, capacity, study_seconds)
    status = json.loads(subprocess.check_output([str(ROOT / 'benchmarks/.venv/bin/python'),
        str(HERE.parent / 'gpu_queue.py'), 'status'], text=True))
    write(directory / 'admission-status.json', status)
    gpu_queue.enqueue(QUEUE, json.loads((directory / 'queue.json').read_text()))
    for path in (QUEUE / 'ready').glob('*.json'):
        if json.loads(path.read_text())['label'] == label:
            path.rename(QUEUE / 'ready' / ('!!!!!!!!!!!!!!!!!!!!sft-priority-' + label + '.json'))
            write(QUEUE / 'jobs' / label / 'priority-receipt.json', dict(reason=
                'Scoped large-SFT priority; move only the own never-launched marker. Active workers finish.'))
    print('Admitted bounded stage', label, flush=True)
    return label


def run(pilot, version):
    state_path = ARTIFACTS / ('sft-campaign-' + version + '.json')
    state = dict(pilot=pilot, baseline=[], candidate=[], complete=False)
    write(state_path, state)
    original_job, original = closed(pilot)
    if len(original['steps']) != 3 or sum(row['new_gradient_update'] for row in original['steps']) < 2:
        raise ValueError('Pilot did not complete3 real updates including positive-learning-rate displacement')
    initial = original_job / 'worker/consumer/run/initial-adapter.safetensors'
    checkpoint = host_checkpoint(original_job, '/output/run/trainer/checkpoint-2')
    restored_label = admit('sft-default-unsloth-restore1-' + version, seconds=1,
        pilot_steps=1, resume=checkpoint, initial=initial)
    restored_job, restored = closed(restored_label)
    from peft_state import verify_repeatability
    proof_path = ARTIFACTS / ('sft-restore-proof-' + version + '.json')
    if proof_path.exists():
        proof = json.loads(proof_path.read_text())
    else:
        proof = verify_repeatability(original_job, restored_job)
        write(proof_path, proof)
    if not proof['continuation_state_valid']:
        raise ValueError('Fresh adapter/Adam/scheduler/RNG/input continuation failed')
    # Start both long arms from the common untrained adapter, not from the pilot.
    prior = 0.
    resume = None
    for stage in (1, 2):
        label = admit(f'sft-default-unsloth-hour{stage}-' + version, seconds=3600 if stage == 1 else max(1, int(7200-prior)+1),
            resume=resume, prior=prior, initial=initial, study_seconds=7200)
        job, result = closed(label)
        state['baseline'].append(str(job)); write(state_path, state)
        prior = result['training_seconds']
        resume = host_checkpoint(job, result['latest_checkpoint'])
    match_step = result['steps'][-1]['step']
    baseline_job, baseline_pilot = original_job, original
    capacity_label = admit('sft-default-optimized-capacity3-' + version, arm='optimized',
        seconds=1, pilot_steps=3, initial=initial, capacity=True)
    closed(capacity_label)
    candidate_pilot_label = admit('sft-default-optimized-pilot3-' + version, arm='optimized',
        seconds=1, pilot_steps=3, initial=initial)
    candidate_pilot_job, candidate_pilot = closed(candidate_pilot_label)
    calls = candidate_pilot.get('optimization', {}).get('direct_calls', {})
    if len(calls) != 15 or not all(calls.values()):
        raise ValueError('Candidate did not execute its admitted optimization')
    if [row['sha256'] for row in original['training_inputs']] != [row['sha256'] for row in candidate_pilot['training_inputs']]:
        raise ValueError('Short optimized screen consumed different batches or response masks')
    native_seconds = sum(row['cycle_seconds'] for row in baseline_pilot['steps'][1:])
    candidate_seconds = sum(row['cycle_seconds'] for row in candidate_pilot['steps'][1:])
    screen = dict(control_seconds=native_seconds, candidate_seconds=candidate_seconds,
        candidate_over_control=candidate_seconds/native_seconds,
        scope='Two matched post-first-update steps; a bounded performance screen, not sustained MFU')
    write(ARTIFACTS / ('sft-optimized-screen-' + version + '.json'), screen)
    if candidate_seconds > 1.1*native_seconds:
        raise ValueError('Candidate is clearly slower; profile/fix before admitting2h')
    prior = 0.
    resume = None
    for stage in (1, 2):
        label = admit(f'sft-default-optimized-hour{stage}-' + version, arm='optimized',
            seconds=3600 if stage == 1 else max(1, int(7200-prior)+1),
            resume=resume, prior=prior, initial=initial, match_step=match_step, study_seconds=7200)
        job, result = closed(label)
        state['candidate'].append(str(job)); write(state_path, state)
        prior = result['training_seconds']
        resume = host_checkpoint(job, result['latest_checkpoint'])
    from readout import compare, load_arm
    report = compare(load_arm(state['baseline'], 7200), load_arm(state['candidate'], 7200))
    write(ARTIFACTS / ('sft-default-comparison-' + version + '.json'), report)
    state.update(complete=True, passed=report['passed'])
    write(state_path, state)
    if not report['passed']:
        raise ValueError('Closed convergence gate failed; retain baseline and investigate/fix candidate')
    print('Closed matched2h SFT comparison passed', flush=True)


def short_study(capacity, version):
    state_path = ARTIFACTS / ('sft-campaign-' + version + '.json')
    state = dict(duration_seconds=900, baseline=[], candidate=[], complete=False,
                 two_hour_successor_authorized=False)
    write(state_path, state)
    capacity_job, _ = closed(capacity)
    initial = capacity_job / 'worker/consumer/run/initial-adapter.safetensors'
    label = admit('sft-default-unsloth-15min-'+version, seconds=900, initial=initial)
    baseline_job, baseline = closed(label)
    state['baseline'] = [str(baseline_job)]; write(state_path, state)
    capacity_label = admit('sft-default-optimized-capacity3-'+version, arm='optimized',
        seconds=1, pilot_steps=3, initial=initial, capacity=True)
    closed(capacity_label)
    pilot_label = admit('sft-default-optimized-pilot3-'+version, arm='optimized',
        seconds=1, pilot_steps=3, initial=initial)
    _, candidate = closed(pilot_label)
    calls = candidate.get('optimization', {}).get('direct_calls', {})
    if len(calls) != 15 or not all(calls.values()):
        raise ValueError('Candidate did not execute its saved graphs')
    if [row['sha256'] for row in baseline['training_inputs'][:12]] != [row['sha256'] for row in candidate['training_inputs']]:
        raise ValueError('Short optimized screen consumed different batches or masks')
    native_seconds = sum(row['cycle_seconds'] for row in baseline['steps'][1:3])
    candidate_seconds = sum(row['cycle_seconds'] for row in candidate['steps'][1:])
    write(ARTIFACTS/('sft-optimized-screen-'+version+'.json'), dict(control_seconds=native_seconds,
        candidate_seconds=candidate_seconds, candidate_over_control=candidate_seconds/native_seconds,
        scope='Two matched post-first-update steps with the same warmup LR; provisional screen'))
    if candidate_seconds > 1.1*native_seconds:
        raise ValueError('Candidate is clearly slower; profile/fix before its15min admission')
    label = admit('sft-default-optimized-15min-'+version, arm='optimized', seconds=900,
        initial=initial, match_step=baseline['steps'][-1]['step'])
    candidate_job, _ = closed(label)
    state['candidate'] = [str(candidate_job)]; write(state_path, state)
    from readout import compare, load_arm
    report = compare(load_arm(state['baseline']), load_arm(state['candidate']))
    destination = ARTIFACTS/('sft-default-comparison-'+version+'.json')
    write(destination, report)
    from plot import plot
    plot(report, destination.with_suffix('.png'))
    state.update(complete=True, passed=report['passed']); write(state_path, state)
    print('Closed15min SFT comparison; passed='+str(report['passed']), flush=True)
    if not report['passed']:
        raise ValueError('Retained15min quality gate failed; investigate/fix before longer work')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', required=True)
    parser.add_argument('--version', required=True)
    parser.add_argument('--short15', action='store_true')
    args = parser.parse_args()
    (short_study if args.short15 else run)(args.pilot, args.version)
