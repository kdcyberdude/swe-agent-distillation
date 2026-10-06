"""ROOT fixed group6: original producer, strict gate, exact retirement, real update."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / 'experiments/FRESHHEADPP1THREEFASTAPI5ITER6'
EPOCH = (711554, 8530121, '0b598543b3fd4e92b98dc812bcaf85e8')
PINS = {
    'orchestration/root_matched_MLP_to_original_update5_v1.py':
        '20c0370b5de64d0154e214e58512758852e1186a9ec94ea3b07b9723644962c8',
    'orchestration/root_close_actual_PP1_p5_pool_v1.py':
        '057e29ebd8fcc320b292f960fe027eb7b9ef17ebe9a1d1332a0bae282c827cd6',
    'reports/group6_original_V6_producer_drygate_mixed_UPDATE6_ROOT_future_argv_v1.json':
        '64dc6625f66c008e96ed982e1c395f0ddafa9d37c8f25db8dde052b9a26177d4',
    'orchestration/native_p5_actual_qualified_PP1_pool_v1.json':
        '6afe0309a268722120afd594bdab1bcce07452395578434367b348de7647dc1f',
    'reports/ROOT_actual_native_p5_all_three_serving_sync_v1.json':
        '4145f0c3b2da1a1e2a253300bf92cc60762ee58a64e23ebc3d5d724a37752c9e',
    'experiments/FRESHHEADPP1THREEFASTAPI5ITER6/parent_owned_v1.json':
        'f50d7b6673e5b843bae530153692f6a5d83fa0824dcf1c0fec7e301353fb8ded',
}


def branch(ready):
    if ready['status'] == 'genuine_zero_variance_no_update': return 'zero_variance'
    if ready['status'] == 'complete_native_K6_strict_CPU_gate_pass': return 'mixed'
    raise RuntimeError('Original complete-group CPU gate must pass before retirement')


def prepared():
    for relative, digest in PINS.items():
        if hashlib.sha256((LAB / relative).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Fixed original source/actual owner pin changed: ' + relative)
    template = json.loads((LAB / 'reports/group6_original_V6_producer_drygate_mixed_UPDATE6_ROOT_future_argv_v1.json').read_text())
    dry, live = template['ROOT_dry_gate_argv'], template['ROOT_mixed_reward_update6_future_argv']
    if live != dry[:2] + ['--execute'] + dry[2:]:
        raise RuntimeError('Only original execute flag may distinguish update argv')
    return template


def main(execute=False):
    template = prepared()
    if not execute:
        print(json.dumps({'CPU_dry_only': True, 'runtime_actions': 0,
            'original_owner': list(EPOCH), 'order': ['producer', 'strict_gate', 'exact_retirement', 'mixed_only_update6'],
            'zero_variance_has_no_Step_export_or_GPU_launch': True})); return
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('ROOT controller requires CUDA hidden')
    import root_matched_MLP_to_original_update5_v1 as original
    original.EPOCH = EPOCH
    owner = json.loads((OUT / 'parent_owned_v1.json').read_text())
    environment = {**os.environ, **template['ROOT_parent_environment']}
    deadline = time.monotonic() + 7200
    while True:
        query = subprocess.run(['systemctl', '--user', 'show', owner['unit'],
            '-p', 'ActiveState', '-p', 'MainPID', '-p', 'InvocationID'],
            capture_output=True, text=True, check=True, timeout=8)
        row = dict(line.split('=', 1) for line in query.stdout.splitlines() if '=' in line)
        pid = int(row.get('MainPID', '0')); stat = Path('/proc') / str(pid) / 'stat'
        ticks = int(stat.read_text().rsplit(')', 1)[1].split()[19]) if pid and stat.exists() else None
        if original.checked_properties(row, ticks): break
        if time.monotonic() >= deadline:
            raise RuntimeError('Original group6 natural wait expired; no signals sent')
        time.sleep(10)
    result = json.loads((OUT / 'result.json').read_text())
    if (result['status'], result['iteration'], result['terminal_attempts'], result['retry_count']) != ('complete_capture', 6, 6, 0):
        raise RuntimeError('Prescribed original sixth capture must complete')
    if [episode['seed'] for episode in result['episodes']] != list(range(2026100530, 2026100536)):
        raise RuntimeError('Exact six original seeds required; no retries or filtering')
    original.run_once('original_group6_native_packaging', template['ROOT_native_packaging_argv'], OUT, environment)
    original.run_once('original_group6_strict_dry_gate', template['ROOT_dry_gate_argv'], OUT, environment)
    gate = json.loads(json.loads((OUT / 'root_original_group6_strict_dry_gate_execution_v1.json').read_text())['stdout'])
    decision = branch(gate)
    original.run_once('original_P5_five_owner_retirement', ['/usr/bin/python3', str(LAB /
        'orchestration/root_close_actual_PP1_p5_pool_v1.py'), '--execute'], OUT, environment)
    if decision == 'mixed':
        original.run_once('original_update6_launch', template['ROOT_mixed_reward_update6_future_argv'], OUT, environment)
    else:
        path = OUT / 'root_original_group6_zero_variance_no_update_v1.json'
        with path.open('x') as stream:
            json.dump({'kind': 'ROOT_original_group6_zero_variance_no_update_v1',
                'original_CPU_gate': gate, 'iteration': 6, 'fresh_rollouts': 6,
                'actual_optimizer_updates_unchanged': 5, 'current_policy_unchanged': 'native-p5',
                'optimizer_steps': 0, 'GPU_launches': 0, 'new_export_or_fresh_checkpoint_resume': False},
                stream, indent=2, sort_keys=True); stream.write('\n')
        print(json.dumps({'original_group6_complete_zero_variance': True,
            'actual_updates_unchanged': 5, 'next': 'Original final serving restart and paired evaluation'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    main(parser.parse_args().execute)
