"""One ROOT transition: closed prescribed group4 -> original verified update4."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

import qatservicev90_eval_parent_support_v1 as owned

LAB = Path(__file__).resolve().parents[1]
PACKET = LAB / 'reports/group4_original_V6_update_ROOT_future_argv_v1.json'
PACKET_SHA = 'c795b4e2e61b098bb26a8cb27ebf2580844412e8f0c3aba40ef7aaef1adabefc'
GROUP = LAB / 'experiments/FRESHHEADPP1THREEFASTAPI5ITER4'


def link(path):
    return {'path': str(path), 'sha256': owned.sha(path)}


def checked_packet():
    assert owned.sha(PACKET) == PACKET_SHA
    packet = json.loads(PACKET.read_text())
    for key in ('previous_successful_same_source_actual_argv', 'resume_state', 'exact_retirement_helper'):
        spec = packet[key]
        assert owned.sha(Path(spec['path'])) == spec['sha256']
    return packet


def command(argv, name):
    result = subprocess.run(argv, text=True, capture_output=True)
    receipt = GROUP / ('root_' + name + '_execution_v1.json')
    owned.create(receipt, {'UTC': datetime.now(timezone.utc).isoformat(), 'argv': argv,
        'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr,
        'transition_source_sha256': owned.sha(Path(__file__))})
    print(json.dumps({'phase': name, 'returncode': result.returncode, 'receipt': link(receipt)}), flush=True)
    if result.returncode:
        raise RuntimeError('Original phase failed; inspect preserved ' + str(receipt))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    packet = checked_packet()
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'packet': link(PACKET), 'runtime_actions': 0})); return
    owner = json.loads((GROUP / 'parent_owned_v1.json').read_text())
    assert (owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) == (
        528795, 6531842, 'c72adc396e72457c855badab51779c83')
    deadline = time.monotonic() + 9000
    while not (GROUP / 'result.json').exists():
        assert time.monotonic() < deadline, 'Original collector deadline reached'
        current = owned.identity(owned.Ops(), owner['unit'], owner['allowed_cmdlines'], invocation=owner['invocation_id'])
        assert all(current[k] == owner[k] for k in ('main_pid', 'main_start_ticks', 'control_group'))
        time.sleep(20)
    result = json.loads((GROUP / 'result.json').read_text())
    assert (result['status'], result['iteration'], result['terminal_attempts'], result['retry_count']) == ('complete_capture', 4, 6, 0)
    assert [row['seed'] for row in result['episodes']] == list(range(2026100510, 2026100516))
    packet = checked_packet()
    dry = command(packet['ROOT_dry_argv'], 'original_update4_CPU_gate')
    ready = json.loads(dry.stdout)
    if ready['status'] == 'genuine_zero_variance_no_update':
        print(json.dumps({'status': ready['status'], 'optimizer_steps': 0, 'actors_retained_for_next_group': True}), flush=True)
        return
    assert ready['status'] == 'complete_native_K6_strict_CPU_gate_pass'
    assert ready['gate']['every_original_attempt_retained'] and ready['gate']['optimizer_steps'] == 0
    command(['/usr/bin/python3', packet['exact_retirement_helper']['path']], 'exact_P3_pool_retirement')
    packet = checked_packet()
    launched = command(packet['ROOT_execute_argv'], 'original_update4_launch')
    print(launched.stdout, flush=True)


if __name__ == '__main__':
    main()
