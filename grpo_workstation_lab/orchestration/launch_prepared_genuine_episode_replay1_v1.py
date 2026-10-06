"""Finish the unlaunched replay admission after its two narrow CPU preflight fixes."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
O = G / 'experiments/GENUINEEPISODEWORLD3REPLAY1'
sys.path[:0] = [str(G / 'orchestration'), str(G / 'adapters')]
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease
import genuine_episode_world3_replay_v3 as replay
load = lambda path: json.loads(path.read_text())

def main():
    assert not (O / 'parent_admission_v1.json').exists() and not (O / 'parent_owned_v1.json').exists()
    m = load(O / 'manifest.json')
    p.create(O / 'parent_failed_CPU_preflight_manifest_v2.json', m)
    p.create(O / 'parent_failed_CPU_preflight_v2.json', {
        'error': 'baseline self link cannot be included inside its own SHA source map',
        'GPU_launched': False, 'CUDA_initialized': False})
    candidate = G / 'reports/genuine_episode_world3_replay_v3_CPU_candidate.json'
    c = load(candidate)
    assert c['CPU_tests_passed'] == 4 and c['unchanged_GPU_run_bytecode']
    m['source_sha256'].update(c['source_sha256'])
    for path in (candidate, Path(__file__)):
        m['source_sha256'][str(path.relative_to(R))] = p.sha(path)
    m['command'] = [value.replace('genuine_episode_world3_replay_v2.py',
        'genuine_episode_world3_replay_v3.py') for value in m['command']]
    lease.atomic_json(O / 'manifest.json', m)
    _, episodes = replay.preflight(O / 'manifest.json')
    assert len(episodes) == 1 and len(episodes[0]['segments']) == 24
    p.create(O / 'parent_actual_complete_episode_CPU_preflight_v1.json', {
        'utc': datetime.now(timezone.utc).isoformat(), 'complete_episode_verified': True,
        'actual_segments': 24, 'actor_rerun': False, 'manifest_sha256': p.sha(O / 'manifest.json'),
        'optimizer_steps': 0})
    ops = p.Ops()
    state = load(lease.STATE)
    live = [row for row in state['leases'] if ops.show(row['unit'])['ActiveState'] in ('active', 'activating')]
    cpu = 12 + sum(row['cpu_threads'] for row in live)
    ram = 108 + sum(row['host_ram_peak_gib_estimate'] + row['host_ram_reserve_gib'] for row in live)
    assert cpu <= os.cpu_count() and ram < 214.95
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 29712))
    p.create(O / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(O / 'manifest.json'), 'aggregate_RAM_GiB': ram,
        'aggregate_CPU': cpu, 'optimizer_steps': 0})
    argv = ['/usr/bin/python3', str(G / 'orchestration/lease_run_parallel_v1.py'), str(O / 'manifest.json')]
    result = subprocess.run(argv, capture_output=True, text=True, timeout=45)
    p.create(O / 'parent_launch_return_v1.json', {'returncode': result.returncode,
        'stdout': result.stdout, 'stderr': result.stderr})
    assert result.returncode == 0, result.stderr
    inner = load(O / 'launch.json')
    assert inner['argv'] == lease.systemd_command(m) and inner['returncode'] == 0
    start = m['command'].index(str(R / 'benchmarks/.venv/bin/torchrun'))
    allowed = [m['command'][start:], [str(R / 'benchmarks/.venv/bin/python'), *m['command'][start:]]]
    owner = p.identity(ops, m['unit'], allowed, invocation=p._returned_invocation(m['unit'], inner['stderr']))
    owner['allowed_cmdlines'] = allowed
    assert str(owner['main_pid']) == json.loads(result.stdout)['main_pid_at_launch']
    p.create(O / 'parent_owned_v1.json', owner)
    print(json.dumps({'launched_once': True, 'complete_genuine_episode': True,
                      'actual_segments': 24, 'owner': owner}))

if __name__ == '__main__':
    main()
