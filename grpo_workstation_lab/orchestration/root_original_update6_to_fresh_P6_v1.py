"""ROOT one-time natural UPDATE6 closure followed by the original fresh P6 restore."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
LAB = Path(__file__).resolve().parents[1]
OUT = LAB / 'experiments/RESUMNATIVEK6UPDATE6'
UNIT = 'grpo-lab-resumnativek6update6.service'
EPOCH = (735191, 8698210, '5382613862ce4140be4e19584ffefbc8')
PINS = {'orchestration/root_matched_MLP_to_original_update5_v1.py': '20c0370b5de64d0154e214e58512758852e1186a9ec94ea3b07b9723644962c8', 'orchestration/root_close_actual_native_update6_v1.py': '9cc7ae9d5b444607736db4d7c0f38e9b25537ead86b891b43fb2e3530ffeae38', 'reports/root_original_UPDATE6_P6_unexecuted_source_templates_v1.json': 'fa69363d134c6347e410e36db72b1f1b018077af4cad6036705f20d6d390be56', 'experiments/RESUMNATIVEK6UPDATE6/parent_owned_v1.json': '19ebca85d511c137723cb7a1a91194e421dcba2ffdaecc0fe10b731e495ec564', 'experiments/RESUMNATIVEK6UPDATE6/manifest.json': '5356a174978ad4e5c957ebc40773c5b661d7c458fbbeb6133fa954f9579b12e8'}

def run_once(label, argv, environment):
    path = OUT / ('root_' + label + '_execution_v1.json')
    if path.exists():
        raise RuntimeError('One-time execution receipt already exists: ' + str(path))
    result = subprocess.run(argv, env=environment, capture_output=True, text=True)
    row = {'kind': 'ROOT_original_update6_fresh_P6_execution_v1', 'argv': argv, 'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
    with path.open('x') as stream:
        json.dump(row, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps({'phase': label, 'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'returncode': result.returncode}), flush=True)
    if result.returncode:
        raise RuntimeError(label + ' failed; inspect preserved receipt')

def main(execute=False):
    for relative, digest in PINS.items():
        if hashlib.sha256((LAB / relative).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Fixed source or actual owner binding changed: ' + relative)
    if not execute:
        print(json.dumps({'CPU_dry_only': True, 'original_owner': list(EPOCH), 'runtime_actions': 0}))
        return
    import root_matched_MLP_to_original_update5_v1 as monitor
    monitor.EPOCH = EPOCH
    template = json.loads((LAB / 'reports/root_original_UPDATE6_P6_unexecuted_source_templates_v1.json').read_text())
    environment = {**os.environ, **template['ROOT_parent_environment']}
    deadline = time.monotonic() + 10800
    while True:
        result = subprocess.run(['systemctl', '--user', 'show', UNIT, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'InvocationID'], capture_output=True, text=True, check=True)
        row = dict((line.split('=', 1) for line in result.stdout.splitlines() if '=' in line))
        pid = int(row.get('MainPID', '0'))
        stat = Path('/proc') / str(pid) / 'stat'
        ticks = int(stat.read_text().rsplit(')', 1)[1].split()[19]) if pid and stat.exists() else None
        if monitor.checked_properties(row, ticks):
            break
        if time.monotonic() >= deadline:
            raise RuntimeError('UPDATE6 wait deadline exceeded; no owner stopped')
        time.sleep(20)
    run_once('original_update6_natural_closure', ['/usr/bin/python3', str(LAB / 'orchestration/root_close_actual_native_update6_v1.py'), '--execute'], environment)
    proof = json.loads((OUT / 'root_actual_complete_update_export_v1.json').read_text())
    if proof.get('status') != 'pass_update_export_only' or proof.get('actual_optimizer_updates') != 6:
        raise RuntimeError('Qualified original sixth update/export required')
    run_once('original_fresh_P6_launch', template['ROOT_original_fresh_P6_restore_argv_template'], environment)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    main(parser.parse_args().execute)
