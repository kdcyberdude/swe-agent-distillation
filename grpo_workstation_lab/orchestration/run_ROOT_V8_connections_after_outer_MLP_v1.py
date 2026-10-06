"""ROOT exact-once three cold connection controls after the verified training cycle."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import run_ROOT_CURRENT_update_fresh_controlled_arm_v1 as common

LAB = common.L
QUALIFIER = LAB / 'reports/ROOT_actual_native_CURRENT_outer_MLP_cycle_qualification_v1.json'
ARMS = ('eight_before', 'thirtytwo', 'eight_after')
EXPECTED = (8, 32, 8)


def run_once(argv, path):
    """Component parents print JSON events, including an exact closed receipt."""
    stdout, stderr = path.with_suffix('.stdout.txt'), path.with_suffix('.stderr.txt')
    start = common.anchor()
    with stdout.open('x') as out, stderr.open('x') as err:
        result = subprocess.run(argv, stdout=out, stderr=err, env=os.environ.copy())
    execution = {'argv': argv, 'returncode': result.returncode, 'start': start, 'end': common.anchor(),
                 'stdout': common.link(stdout), 'stderr': common.link(stderr)}
    common.create(path, execution)
    common.require(result.returncode == 0, 'Connection control failed; preserved execution: ' + str(path))
    events = [json.loads(line) for line in stdout.read_text().splitlines() if line.strip()]
    common.require(events and events[-1]['event'] == 'six_GPU_component_closed', 'Actual closed component receipt required')
    proof = common.checked(events[-1]['receipt'])
    common.require(proof['status'] == 'pass' and proof['lease']['ended'] is True, 'Successful naturally ended control required')
    return {'execution': common.link(path), 'closed': events[-1]['receipt']}


def execute(control_path, control_sha):
    common.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'ROOT successor must hide CUDA')
    control = common.checked({'path': str(control_path.resolve()), 'sha256': control_sha})
    common.require(control['kind'] == 'ROOT_connections_after_outer_MLP_exact_once_v1'
                   and control['controller_source'] == common.link(Path(__file__)), 'Frozen exact ROOT sequence required')
    for key in ('parent_preparation', 'parent_focused_checks', 'worker_review'):
        common.checked(control[key])
    common.require(common.sha(control['parent_source']['path']) == control['parent_source']['sha256'], 'Frozen parent source changed')
    checks = common.checked(control['parent_focused_checks'])
    common.require(checks['status'] == 'pass' and checks['preparation'] == control['parent_preparation'], 'Matching focused launch checks required')
    started = time.monotonic()
    while not QUALIFIER.exists():
        verification = LAB / 'reports/ROOT_actual_native_CURRENT_outer_MLP_verification_execution_v1.json'
        if verification.exists():
            common.require(json.loads(verification.read_text())['returncode'] == 0, 'Predecessor verification failed; inspect original logs')
        for ident in ('RESUMNATIVEK6UPDATECURRENTOUTERMLP1', 'RESUMNATIVEK6RESTOREV6CURRENTOUTERMLP1'):
            owner_path = LAB / 'experiments' / ident / 'parent_owned_v1.json'
            if owner_path.exists():
                owner = json.loads(owner_path.read_text())
                result = subprocess.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'ActiveState', '-p', 'MainPID', '-p', 'InvocationID'],
                                        check=True, capture_output=True, text=True)
                props = dict(line.split('=', 1) for line in result.stdout.splitlines())
                common.require(props['InvocationID'] in ('', owner['invocation_id']) and props['ActiveState'] != 'failed',
                               'Predecessor owner changed or failed; no successor admitted')
        common.require(time.monotonic() - started < 14400, 'Predecessor still unverified; no successor admitted')
        time.sleep(5)
    prior_ref = common.link(QUALIFIER)
    prior = common.checked(prior_ref)
    common.require(prior['status'] == 'pass' and prior['actual_CURRENT_P4_group5_cycle_correctness_qualified'] is True,
                   'Actual strict closed predecessor correctness required')
    results = []
    for arm, expected in zip(ARMS, EXPECTED):
        argv = ['/usr/bin/python3', '-B', control['parent_source']['path'], '--execute', '--arm', arm,
                '--expected-connections', str(expected), '--preparation-sha', control['parent_preparation']['sha256'],
                '--worker-review', control['worker_review']['path'], '--worker-review-sha', control['worker_review']['sha256'],
                '--preceding-qualification', prior_ref['path'], '--preceding-qualification-sha', prior_ref['sha256']]
        result = run_once(argv, LAB / 'reports' / ('ROOT_actual_V8_connections_' + arm + '_execution_v1.json'))
        results.append({'arm': arm, 'expected_connections': expected, **result})
        print(json.dumps({'event': 'cold_connection_control_closed', **results[-1]}), flush=True)
    proof = LAB / 'reports/ROOT_actual_V8_connections_three_cold_controls_closed_v1.json'
    common.create(proof, {'kind': 'ROOT_actual_V8_connections_three_cold_controls_closed_v1', 'status': 'pass',
        'control': {'path': str(control_path.resolve()), 'sha256': control_sha}, 'preceding_qualification': prior_ref,
        'arms': results, 'complete': common.anchor(), 'full_model_speed_qualified': False, 'overall_goal_complete': False})
    print(json.dumps({'event': 'all_three_cold_connection_controls_closed', 'proof': common.link(proof)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--control', type=Path)
    parser.add_argument('--control-sha')
    args = parser.parse_args()
    if args.execute:
        common.require(args.control is not None and args.control_sha, 'Typed frozen control required')
        execute(args.control, args.control_sha)
    else:
        print(json.dumps({'status': 'CPU_dry_only', 'GPU_actions': 0, 'service_actions': 0}))


if __name__ == '__main__':
    main()
