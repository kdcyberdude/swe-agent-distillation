"""ROOT one-time spare-GPU queue after actual final evaluation admission."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

LAB = Path(__file__).resolve().parents[1]
QUEUE = LAB / 'reports/ROOT_final_spare_5090_probe_queue_v1.json'
QUEUE_SHA = '1d65c0e56b8d0711570d97619eef623c362198bc76624d5610a95f59ec394987'
MONITOR_SHA = '20c0370b5de64d0154e214e58512758852e1186a9ec94ea3b07b9723644962c8'
FINAL = LAB / 'experiments/PAIRINTERNALFINALBOOT3A'
OUT = LAB / 'reports/final_spare_5090_queue_execution_v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight():
    if digest(QUEUE) != QUEUE_SHA or digest(LAB /
            'orchestration/root_matched_MLP_to_original_update5_v1.py') != MONITOR_SHA:
        raise RuntimeError('Original queue or epoch monitor changed')
    queue = json.loads(QUEUE.read_text())
    for row in queue['queue']:
        if row['GPU'] != 5 or row['production_or_full_cycle_admission'] is not False:
            raise RuntimeError('Only the five prescribed GPU5 components')
        for key, pin in (('ROOT_execute_argv', 'parent_sha256'),
                ('exact_natural_terminal_closure_argv', 'closure_sha256')):
            if digest(Path(row[key][1])) != row[pin]:
                raise RuntimeError('Original parent or closure changed: ' + row['id'])
    return queue


def properties(monitor, owner):
    monitor.EPOCH = (owner['main_pid'], owner['main_start_ticks'], owner['invocation_id'])
    result = subprocess.run(['systemctl', '--user', 'show', owner['unit'], '-p',
        'ActiveState', '-p', 'MainPID', '-p', 'InvocationID'], capture_output=True,
        text=True, check=True)
    row = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
    pid = int(row.get('MainPID', '0'))
    stat = Path('/proc') / str(pid) / 'stat'
    ticks = int(stat.read_text().rsplit(')', 1)[1].split()[19]) if pid and stat.exists() else None
    return monitor.checked_properties(row, ticks)


def run_once(name, argv, environment):
    path = OUT / (name + '.json')
    if path.exists():
        raise RuntimeError('Saved execution exists; no duplicate launch: ' + name)
    result = subprocess.run(argv, env=environment, capture_output=True, text=True)
    with path.open('x') as stream:
        json.dump({'argv': argv, 'returncode': result.returncode,
            'stdout': result.stdout, 'stderr': result.stderr}, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'phase': name, 'path': str(path), 'sha256': digest(path),
        'returncode': result.returncode}), flush=True)
    if result.returncode:
        raise RuntimeError('Inspect preserved failure before continuing: ' + name)


def main(execute=False, final_owner_sha=None):
    queue = preflight()
    if not execute:
        print(json.dumps({'CPU_dry_only': True, 'prescribed_components': len(queue['queue']),
            'runtime_actions': 0, 'final_actual_owner_required': True})); return
    owner_path = FINAL / 'parent_owned_v1.json'
    if final_owner_sha is None or digest(owner_path) != final_owner_sha:
        raise RuntimeError('Literal actual final-evaluation owner SHA required')
    owner = json.loads(owner_path.read_text())
    if owner['unit'] != 'grpo-lab-pairinternalfinalboot3a.service':
        raise RuntimeError('Original final paired evaluator namespace required')
    import root_matched_MLP_to_original_update5_v1 as monitor
    if properties(monitor, owner):
        raise RuntimeError('Final evaluator must already be admitted and active')
    OUT.mkdir()  # Refuses repeating a prior whole queue execution.
    (OUT / 'actual_final_owner_binding.json').write_text(json.dumps({
        'path': str(owner_path), 'sha256': final_owner_sha, 'owner': owner,
        'queue_sha256': QUEUE_SHA, 'source_sha256': digest(Path(__file__)),
        'production_or_full_cycle_admission': False}, indent=2) + '\n')
    environment = {**os.environ, **queue['ROOT_environment']}
    for row in queue['queue']:
        run_once(row['id'] + '_launch', row['ROOT_execute_argv'], environment)
        path = LAB / 'experiments' / row['id'] / 'parent_owned_v1.json'
        actual = json.loads(path.read_text())
        if actual['unit'] != 'grpo-lab-' + row['id'].lower() + '.service':
            raise RuntimeError('Original component namespace required')
        (OUT / (row['id'] + '_owner.json')).write_text(json.dumps({
            'path': str(path), 'sha256': digest(path), 'owner': actual}, indent=2) + '\n')
        deadline = time.monotonic() + 420
        while not properties(monitor, actual):
            if time.monotonic() >= deadline:
                raise RuntimeError('Natural component deadline exceeded; no owner stopped')
            time.sleep(5)
        substitutions = {'<ACTUAL_MAIN>': str(actual['main_pid']),
            '<ACTUAL_START>': str(actual['main_start_ticks']),
            '<ACTUAL_INVOCATION>': actual['invocation_id']}
        closure = [substitutions.get(value, value)
            for value in row['exact_natural_terminal_closure_argv']]
        run_once(row['id'] + '_closure', closure, environment)
    print(json.dumps({'queue_finished': True, 'components': len(queue['queue']),
        'qualification_or_campaign_credit': False}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--final-owner-sha')
    args = parser.parse_args()
    main(args.execute, args.final_owner_sha)
