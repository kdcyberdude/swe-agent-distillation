"""ROOT exact-once component handoff after the current original fresh cycle."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import run_ROOT_CURRENT_update_fresh_controlled_arm_v1 as common
import launch_ROOT_shared_frozen_assigned_six_GPU_dense_v1 as component

RECEIPT = common.L / 'reports/ROOT_actual_native_CURRENT_assigned_six_preparation_verification_execution_v2.json'
IDS = ('RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP2', 'RESUMNATIVEK6RESTOREV6CURRENTASSIGNEDSIXPREP2')


def inspect_existing_owner(ident):
    path = common.L / 'experiments' / ident / 'parent_owned_v1.json'
    if not path.is_file():
        return
    owner = json.loads(path.read_text())
    result = subprocess.run(['systemctl', '--user', 'show', owner['unit'], '-p',
        'ActiveState', '-p', 'MainPID', '-p', 'InvocationID'], capture_output=True, text=True, check=True)
    fields = dict(line.split('=', 1) for line in result.stdout.splitlines())
    common.require(fields['ActiveState'] != 'failed', 'Preceding owner failed; inspect its saved logs: ' + ident)
    if fields['ActiveState'] == 'inactive':
        common.require(fields['MainPID'] == '0' and fields['InvocationID'] in ('', owner['invocation_id']),
            'Preceding terminal owner changed')
    else:
        common.require(fields['ActiveState'] in ('active', 'activating', 'deactivating')
            and fields['InvocationID'] == owner['invocation_id']
            and fields['MainPID'] == str(owner['main_pid']), 'Preceding live owner changed')


def execute(path, digest):
    common.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'ROOT queue must hide CUDA')
    ref = {'path': str(path.resolve()), 'sha256': digest}
    control = common.checked(ref)
    common.require(control['kind'] == 'ROOT_shared_frozen_GPU_dense_after_current_control_v1'
        and control['controller_source'] == common.link(Path(__file__))
        and control['parent_source'] == common.link(Path(component.__file__))
        and control['unchanged_command_source'] == common.link(Path(common.__file__))
        and control['preceding_execution_path'] == str(RECEIPT)
        and control['preceding_qualification_path'] == str(component.PREVIOUS), 'Exact queue source and paths required')
    packet = common.checked(control['source_packet'])
    peer = common.checked(control['independent_review'])
    common.require(control['source_packet'] == common.link(component.READY)
        and peer['reviewed_packet'] == control['source_packet']
        and peer['source_sha256'] == packet['source_sha256'], 'Exact component source review required')
    component.build(control['independent_review'], None)
    common.require(not component.O.exists(), 'Exact-once component namespace must be unused')
    armed = common.L / 'reports/ROOT_shared_frozen_GPU_dense_queue_armed_v1.json'
    common.create(armed, {'control': ref, 'start': common.anchor(), 'status': 'waiting_for_closed_preceding_cycle',
        'GPU_launches': 0, 'training_reruns': 0})
    deadline = time.monotonic() + 7200
    while True:
        common.require(time.monotonic() < deadline, 'Queue deadline exceeded without preceding proof')
        for ident in IDS:
            inspect_existing_owner(ident)
        if RECEIPT.is_file():
            try:
                prior_execution = json.loads(RECEIPT.read_text())
            except json.JSONDecodeError:
                time.sleep(2)
                continue
            common.require(prior_execution['returncode'] == 0
                and prior_execution['result']['actual_CURRENT_P4_group5_cycle_correctness_qualified'] is True,
                'Actual preceding verification must finish successfully')
            break
        time.sleep(2)
    prior = common.link(component.PREVIOUS)
    component.preceding_gate(prior)
    argv = ['/usr/bin/python3', str(Path(component.__file__)), '--execute', '--preparation-sha',
        control['source_packet']['sha256'], '--review', control['independent_review']['path'],
        '--review-sha', control['independent_review']['sha256'], '--preceding-qualification-sha', prior['sha256']]
    common.command_once(argv, common.L / 'reports/ROOT_actual_shared_frozen_GPU_dense_component_execution_v1.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--control', type=Path); parser.add_argument('--control-sha')
    args = parser.parse_args()
    if args.execute:
        common.require(args.control is not None and args.control_sha, 'Exact ROOT control required')
        execute(args.control, args.control_sha)
    else:
        print(json.dumps({'status': 'CPU_dry_no_actions', 'GPU_actions': 0, 'service_actions': 0, 'lease_actions': 0}))
