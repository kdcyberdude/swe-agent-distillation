"""ROOT one-time original UPDATE4 natural terminal to original fresh P4."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

LAB = Path('/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab')
OUT = LAB / 'experiments/RESUMNATIVEK6UPDATE4'
UNIT = 'grpo-lab-resumnativek6update4.service'
INVOCATION = '64e1e99d800b46e48c48d533c8a05d0c'


def pinned(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError('Exact sealed source or future argv changed: ' + str(path))
    return path


def run(argv, filename):
    result = subprocess.run(argv, cwd=LAB.parent, env=os.environ.copy(),
        text=True, capture_output=True, timeout=300)
    with (OUT / filename).open('x') as stream:
        json.dump({'UTC': datetime.now(timezone.utc).isoformat(), 'argv': argv,
            'exit_code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}, stream, indent=2)
        stream.write('\n')
    if result.returncode:
        raise RuntimeError('Original transition command failed; preserve logs and inspect: ' + filename)
    print(json.dumps({'event': filename, 'exit_code': result.returncode}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    if not parser.parse_args().execute:
        print(json.dumps({'status': 'CPU_future_transition_only', 'actions': 0}))
        return
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('ROOT controller CUDA must be hidden')
    packet = pinned(LAB / 'reports/root_close_actual_native_update4_v1_CPU_preparation.json',
        'babc68cbc02266c626429d3228e2d4fa25c2c1b8245bf4f01bf48df62738055d')
    prepared = json.loads(packet.read_text())
    for link in (prepared['closure_helper'], prepared['future_original_P4_restore']):
        pinned(Path(link['path']), link['sha256'])
    future = json.loads(Path(prepared['future_original_P4_restore']['path']).read_text())
    deadline = time.monotonic() + 13200
    while True:
        query = subprocess.run(['systemctl', '--user', 'show', UNIT,
            '--property=ActiveState,SubState,MainPID,InvocationID,Result,ExecMainStatus'],
            capture_output=True, text=True, timeout=8, check=True)
        properties = dict(line.split('=', 1) for line in query.stdout.splitlines())
        if properties.get('InvocationID') != INVOCATION:
            raise RuntimeError('Original invocation changed; no transition authorized')
        if properties['ActiveState'] != 'active':
            if properties['Result'] != 'success' or properties['ExecMainStatus'] != '0':
                raise RuntimeError('Original UPDATE4 failed; inspect logs before any successor')
            break
        if properties['MainPID'] != '550241' or time.monotonic() > deadline:
            raise RuntimeError('Original live owner changed or watch deadline exceeded')
        time.sleep(20)
    run(prepared['future_closure_argv'], 'root_original_update4_natural_closure_execution_v1.json')
    run(future['argv'], 'root_original_freshP4_launch_execution_v1.json')


if __name__ == '__main__':
    main()
