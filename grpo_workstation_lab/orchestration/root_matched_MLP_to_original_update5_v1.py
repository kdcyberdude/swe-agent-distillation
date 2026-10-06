"""ROOT one-time natural benchmark closure followed by original update5."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

LAB = Path(__file__).resolve().parents[1]
BENCH = LAB / 'experiments/RESUMBASESHAREDMLP1'
GROUP = LAB / 'experiments/FRESHHEADPP1THREEFASTAPI5ITER5'
UNIT = 'grpo-lab-resumbasesharedmlp1.service'
EPOCH = (627486, 7449321, '68492209e0a5422fb04d952eb65c992e')
PINS = {
    'orchestration/root_close_actual_BASE_shared_host_MLP_cycle_v1.py':
        '8744585cdbd12a0078a553330017eab1274d1370d2fd1a2b02c0d6998e6f03c1',
    'reports/group5_original_V6_packaging_gate_retirement_update5_ROOT_future_template_v2.json':
        '68549aec9a0c2a3bab62b2846df7351ca395e216141f48ba13d3349527ffb3bb',
    'experiments/RESUMBASESHAREDMLP1/parent_owned_v1.json':
        '2e5ee3d8aee45e4a6305e98de03261310debbe8971a988a4d2c40d8445872cf1',
    'experiments/FRESHHEADPP1THREEFASTAPI5ITER5/root_actual_group5_original_dry_gate_execution_v1.json':
        '926e12b2b74924b58e811f943b73ee0778faec8bcdc96e95a787572f530da9e6',
}


def checked_properties(row, start_ticks=None):
    active = row.get('ActiveState') in ('active', 'activating', 'deactivating')
    invocation, pid = row.get('InvocationID', ''), int(row.get('MainPID', '0'))
    if invocation and invocation != EPOCH[2]:
        raise RuntimeError('Replacement invocation refused')
    if active and (invocation != EPOCH[2] or pid != EPOCH[0] or start_ticks != EPOCH[1]):
        raise RuntimeError('Original active owner epoch required')
    if not active and pid:
        raise RuntimeError('Terminal owner must have no main process')
    # A collected transient unit can have no InvocationID. The unchanged exact
    # closure subsequently requires its saved completion and child evidence.
    return not active


def run_once(label, argv, directory, environment):
    path = directory / ('root_' + label + '_execution_v1.json')
    if path.exists():
        raise RuntimeError('One-time execution receipt already exists: ' + str(path))
    result = subprocess.run(argv, env=environment, capture_output=True, text=True)
    row = {'kind': 'ROOT_matched_MLP_original_update5_execution_v1', 'argv': argv,
        'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
    with path.open('x') as stream:
        json.dump(row, stream, indent=2, sort_keys=True); stream.write('\n')
    print(json.dumps({'phase': label, 'path': str(path),
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'returncode': result.returncode}), flush=True)
    if result.returncode:
        raise RuntimeError(label + ' failed; inspect preserved receipt')


def main(execute=False):
    for relative, digest in PINS.items():
        if hashlib.sha256((LAB / relative).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Fixed source or saved launch binding changed: ' + relative)
    if not execute:
        print(json.dumps({'CPU_dry_only': True, 'original_owner': list(EPOCH),
            'runtime_actions': 0})); return
    template = json.loads((LAB / 'reports/group5_original_V6_packaging_gate_retirement_update5_ROOT_future_template_v2.json').read_text())
    environment = {**os.environ, **template['ROOT_parent_environment']}
    deadline = time.monotonic() + 10800
    while True:
        result = subprocess.run(['systemctl', '--user', 'show', UNIT, '-p', 'ActiveState',
            '-p', 'MainPID', '-p', 'InvocationID'], capture_output=True, text=True, check=True)
        row = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
        pid = int(row.get('MainPID', '0'))
        stat = Path('/proc') / str(pid) / 'stat'
        ticks = int(stat.read_text().rsplit(')', 1)[1].split()[19]) if pid and stat.exists() else None
        if checked_properties(row, ticks):
            break
        if time.monotonic() >= deadline:
            raise RuntimeError('Benchmark wait deadline exceeded; no owner stopped')
        time.sleep(20)
    run_once('matched_MLP_natural_closure', ['/usr/bin/python3', str(LAB /
        'orchestration/root_close_actual_BASE_shared_host_MLP_cycle_v1.py'), '--execute'], BENCH, environment)
    lease = json.loads((BENCH / 'root_actual_exact_lease_closed_v1.json').read_text())
    if lease['original_owner']['invocation_id'] != EPOCH[2] or not lease['ended_lease'].get('ended'):
        raise RuntimeError('Exact ended benchmark lease required before original update5')
    run_once('original_update5_launch', template['ROOT_mixed_reward_update5_argv'], GROUP, environment)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    main(parser.parse_args().execute)
