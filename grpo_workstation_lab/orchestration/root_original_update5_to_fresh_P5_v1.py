"""ROOT one-time natural UPDATE5 closure followed by the original fresh P5 restore."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / 'experiments/RESUMNATIVEK6UPDATE5'
UNIT = 'grpo-lab-resumnativek6update5.service'
EPOCH = (661005, 7937652, '067cda4052e34fbe9b588210db2d121e')
PINS = {
    'orchestration/root_matched_MLP_to_original_update5_v1.py':
        '20c0370b5de64d0154e214e58512758852e1186a9ec94ea3b07b9723644962c8',
    'orchestration/root_close_actual_native_update5_v1.py':
        '6f7794661c80d4898c47112a452651c55ce0556780685de73dffe7d643b42bb5',
    'reports/future_original_V6_native_p5_PP1_pool_group6_ROOT_argv_template_v1.json':
        '77509dcbec3a97642405794d7f283d89ae430cef57f4f9c7d25a89ac2fa914b7',
    'experiments/RESUMNATIVEK6UPDATE5/parent_owned_v1.json':
        '6740cf46ea8ea751692975e7b2eae57fa33336467c9a1a57f27955ca352ba529',
    'experiments/RESUMNATIVEK6UPDATE5/manifest.json':
        'fc05096600a8e36d5919cf28c8093344d9e5328eb33b1770f8af0aed56d22536',
}


def run_once(label, argv, environment):
    path = OUT / ('root_' + label + '_execution_v1.json')
    if path.exists():
        raise RuntimeError('One-time execution receipt already exists: ' + str(path))
    result = subprocess.run(argv, env=environment, capture_output=True, text=True)
    row = {'kind': 'ROOT_original_update5_fresh_P5_execution_v1', 'argv': argv,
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
            raise RuntimeError('Fixed source or actual owner binding changed: ' + relative)
    if not execute:
        print(json.dumps({'CPU_dry_only': True, 'original_owner': list(EPOCH),
            'runtime_actions': 0})); return
    import root_matched_MLP_to_original_update5_v1 as monitor
    monitor.EPOCH = EPOCH
    template = json.loads((LAB / 'reports/future_original_V6_native_p5_PP1_pool_group6_ROOT_argv_template_v1.json').read_text())
    environment = {**os.environ, **template['ROOT_parent_environment']}
    deadline = time.monotonic() + 10800
    while True:
        result = subprocess.run(['systemctl', '--user', 'show', UNIT, '-p', 'ActiveState',
            '-p', 'MainPID', '-p', 'InvocationID'], capture_output=True, text=True, check=True)
        row = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
        pid = int(row.get('MainPID', '0'))
        stat = Path('/proc') / str(pid) / 'stat'
        ticks = int(stat.read_text().rsplit(')', 1)[1].split()[19]) if pid and stat.exists() else None
        if monitor.checked_properties(row, ticks):
            break
        if time.monotonic() >= deadline:
            raise RuntimeError('UPDATE5 wait deadline exceeded; no owner stopped')
        time.sleep(20)
    run_once('original_update5_natural_closure', ['/usr/bin/python3', str(LAB /
        'orchestration/root_close_actual_native_update5_v1.py'), '--execute'], environment)
    proof = json.loads((OUT / 'root_actual_complete_update_export_v1.json').read_text())
    if proof.get('status') != 'pass_update_export_only' or proof.get('actual_optimizer_updates') != 5:
        raise RuntimeError('Qualified original fifth update/export required')
    run_once('original_fresh_P5_launch', template['ROOT_prepool_original_fresh_P5_restore_argv_template'], environment)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    main(parser.parse_args().execute)
