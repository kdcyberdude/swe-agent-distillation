"""Read-only six-card observer, armed before the new exact update owner exists."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import run_ROOT_CURRENT_update_fresh_controlled_arm_v1 as common

ARTIFACT = common.L / 'experiments/RESUMNATIVEK6UPDATECURRENTCONNECTIONSOUTERMLP1'
UNIT = 'grpo-lab-resumnativek6updatecurrentconnectionsoutermlp1.service'
QUERY = 'index,uuid,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu,utilization.gpu,memory.used'


def observe():
    common.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Observer must hide CUDA')
    owner_path = ARTIFACT / 'parent_owned_v1.json'
    common.require(not owner_path.exists(), 'Arm once before this new owner is published')
    deadline = time.monotonic() + 1800
    while not owner_path.exists():
        common.require(time.monotonic() < deadline, 'No authorized owner appeared; observer created no samples')
        time.sleep(1)
    owner = json.loads(owner_path.read_text())
    common.require(owner['unit'] == UNIT, 'Exact new unit required')
    activity = ARTIFACT / 'ROOT_passive_selected_activity_v1.jsonl'
    samples = 0
    with activity.open('x') as output:
        while True:
            result = subprocess.run(['systemctl', '--user', 'show', UNIT, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'InvocationID'],
                                    capture_output=True, text=True, check=True)
            props = dict(line.split('=', 1) for line in result.stdout.splitlines())
            if props['ActiveState'] in ('inactive', 'failed') and props['MainPID'] == '0':
                common.require(props['InvocationID'] in ('', owner['invocation_id']), 'Terminal epoch changed')
                break
            common.require(props['ActiveState'] == 'active' and props['MainPID'] == str(owner['main_pid'])
                           and props['InvocationID'] == owner['invocation_id'], 'Active original epoch changed')
            before = common.anchor()
            reading = subprocess.run(['nvidia-smi', '-i', '0,1,2,3,4,5', '--query-gpu=' + QUERY,
                                      '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
            row = {'owner_invocation_id': owner['invocation_id'], 'query': QUERY, 'before': before,
                   'after': common.anchor(), 'csv': reading.stdout}
            output.write(json.dumps(row) + '\n'); output.flush(); samples += 1
            time.sleep(5)
        output.flush(); os.fsync(output.fileno())
    proof = ARTIFACT / 'ROOT_passive_selected_activity_closed_v1.json'
    common.create(proof, {'kind': 'ROOT_passive_selected_activity_observer_closed_v1', 'status': 'observer_closed',
        'owner': owner, 'terminal_observation': props, 'end': common.anchor(), 'activity': common.link(activity),
        'samples': samples, 'selected_indices': list(range(6)), 'GPU6_observed': False,
        'CUDA_contexts_created': 0, 'service_actions': 0, 'observer_source': common.link(Path(__file__))})
    print(json.dumps({'event': 'selected_GPU_observer_closed', 'proof': common.link(proof)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--execute', action='store_true')
    if parser.parse_args().execute:
        observe()
    else:
        print(json.dumps({'status': 'CPU_dry_no_actions', 'CUDA_contexts_created': 0, 'service_actions': 0}))
