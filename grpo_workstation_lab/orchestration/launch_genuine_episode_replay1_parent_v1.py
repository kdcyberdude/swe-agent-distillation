"""Preserve the completed first episode and launch one actual all-segment replay."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path[:0] = [str(G / 'orchestration'), str(G / 'adapters')]
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease
import genuine_episode_world3_replay_v2 as replay
load = lambda path: json.loads(path.read_text())
O = G / 'experiments/GENUINEEPISODEWORLD3REPLAY1'

def link(path):
    return {'path': str(path), 'sha256': p.sha(path)}

def main():
    trace = G / 'experiments/NATURAL17OPERATIONTRACEWORLD3PRECISIONV2'
    rows = [load(trace / f'rank_{i}_result.json') for i in range(3)]
    assert all(row['status'] == 'paired_operation_trace_complete' for row in rows)
    owner = load(trace / 'parent_owned_v1.json')
    ops = p.Ops()
    stop = p.stop_owned(ops, owner)
    terminal = p.terminal_owned(ops, owner)
    assert all(ops.start_ticks(row['worker_pid']) != row['worker_start_ticks'] for row in rows)
    with lease.LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load(lease.STATE)
        active = [row for row in state['active_lab_jobs'] if row['unit'] == owner['unit']]
        assert len(active) == 1 and active[0]['main_pid_at_launch'] == str(owner['main_pid'])
        for row in state['leases']:
            if row['unit'] == owner['unit'] and row['main_pid_at_launch'] == str(owner['main_pid']):
                row.update(ended_utc=datetime.now(timezone.utc).isoformat(),
                    original_invocation_id=owner['invocation_id'], end_reason='precision_forward_pair_complete')
        state['active_lab_jobs'] = [row for row in state['active_lab_jobs'] if row['unit'] != owner['unit']]
        lease.atomic_json(lease.STATE, state)
    p.create(trace / 'parent_terminal_cleanup_v1.json', {'original_owner': owner,
        'stop_result': stop, 'terminal': terminal, 'original_workers_absent': True,
        'leases_reconciled': True, 'optimizer_steps': 0})
    p.create(G / 'reports/world3_precision_v2_actual_readout_v1.json', {
        'utc': datetime.now(timezone.utc).isoformat(), 'all_three_actual_pairs_complete': True,
        'raw_result_sha256': {str((trace / f'rank_{i}_result.json').relative_to(R)):
            p.sha(trace / f'rank_{i}_result.json') for i in range(3)},
        'actor_parity': [row['measured_actor_parity'] for row in rows],
        'full_midpoint': [row['full_midpoint_shared_action_difference'] for row in rows],
        'precision_control_did_not_qualify_policy': True, 'optimizer_steps': 0})
    old = G / 'experiments/REAL5K6CAPTUREV3'
    baseline_path = G / 'reports/real5_recovery_root_capture_baseline_v1.json'
    assert p.sha(baseline_path) == '649ee3203d23bb26c0dd9c25caea581981870a7853da95dfcc5ce79fded60a7b'
    baseline = load(baseline_path)
    for relative, digest in baseline['source_sha256'].items():
        assert p.sha(R / relative) == digest, relative
    receipt_path = G / 'reports/real5_k6_episode00_completion_receipt_v2.json'
    join_path = G / 'reports/real5_k6_episode00_complete_capture_join_v2.json'
    assert p.sha(receipt_path) == '4449f2d5c3fdbbf604de7e060371d5d8ef6cca1d6f1c6a868a832bbc1fcc1b5a'
    assert p.sha(join_path) == 'e44f2250db41415dbcfdece5a4eedde61bf6515070f1445a67618a69490e0a40'
    ledger_path = old / 'group/group_real5_v1.json'
    failed = load(ledger_path)['attempts'][0]
    receipt = {**{key: failed[key] for key in ('attempt_index', 'seed', 'run_dir', 'command',
        'service_before', 'service_after', 'docker_cleanup')}, **load(receipt_path)}
    validator_pins = {str(path.relative_to(R)): p.sha(path) for path in
        (G / 'adapters/live_sampler_binding_v2.py', G / 'adapters/real5_complete_capture_v2.py')}
    snapshot_path = G / 'reports/real5_episode00_root_completion_snapshot_v1.json'
    snapshot = {'schema_version': 1, 'kind': 'real5_completed_episode_recovery_snapshot_v1',
        'status': 'complete', 'root_authorized_recovery': True, 'synthetic': False,
        'read_only_no_actor_rerun': True, 'optimizer_admission': False,
        'numerical_actor_qualification': False, 'genuine_K6_group_qualified': False,
        'original_capture_parent_manifest': link(old / 'capture_parent_manifest_v3.json'),
        'immutable_baseline': link(baseline_path), 'original_group_ledger': link(ledger_path),
        'original_failed_attempt': failed, 'completed_receipt': receipt,
        'validation_receipt': link(receipt_path), 'recovery_validator_source_sha256': validator_pins,
        'result': link(Path(failed['run_dir']) / 'result.json'), 'complete_capture_join': link(join_path)}
    p.create(snapshot_path, snapshot)
    parent = load(old / 'capture_parent_manifest_v3.json')
    candidate_path = G / 'reports/genuine_episode_world3_replay_v2_CPU_candidate.json'
    candidate = load(candidate_path)
    assert candidate['CPU_tests_passed'] == 4 and candidate['unchanged_GPU_run_bytecode']
    m = load(G / 'experiments/NATURAL17OPERATIONTRACEWORLD3V1/manifest.json')
    m.update(id=O.name, unit='grpo-lab-genuineepisodeworld3replay1.service',
        kind='genuine_episode_world3_replay_parent_manifest_v1', optimizer_admission=False,
        thresholds_unchanged={'mean_abs': .02, 'max_abs': .1}, head_chunk_size=8,
        capture_parent_manifest=str(old / 'capture_parent_manifest_v3.json'),
        episodes=[{'run_dir': failed['run_dir'], 'recovery_snapshot': link(snapshot_path)}],
        measurement='One complete genuine episode, all 24 real segments, original factory8 forward; no update.')
    m['source_sha256'].update(baseline['source_sha256'])
    m['source_sha256'].update(candidate['source_sha256'])
    m['source_sha256'].update(validator_pins)
    m['source_sha256'].update(parent['repository_source_sha256'])
    m['source_sha256'].update({str((G / relative).relative_to(R)): digest for relative, digest in parent['source_sha256'].items()})
    for path in (snapshot_path, receipt_path, join_path, baseline_path, candidate_path, Path(__file__),
                 replay.previous.REFERENCE_MANIFEST, G / 'reports/genuine_episode_world3_replay_v1_CPU_candidate.json'):
        m['source_sha256'][str(Path(path).relative_to(R))] = p.sha(path)
    m['resource_request'].update(artifact_root=str(O), timeout_seconds=1800, ports=[29712])
    m['command'] = ['/usr/bin/env', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
        'QAT_LAB_GPU_LEASE=1', 'CUDA_DEVICE_ORDER=PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES=2,3,4',
        'OMP_NUM_THREADS=4', 'MKL_NUM_THREADS=4', str(R / 'benchmarks/.venv/bin/torchrun'),
        '--nproc-per-node=3', '--max-restarts=0', '--master-addr=127.0.0.1', '--master-port=29712',
        str(G / 'adapters/genuine_episode_world3_replay_v2.py'), '--manifest', str(O / 'manifest.json')]
    O.mkdir()
    p.create(O / 'manifest.json', m)
    verified_manifest, episodes = replay.preflight(O / 'manifest.json')
    assert len(episodes) == 1 and len(episodes[0]['segments']) == 24
    p.create(O / 'parent_actual_complete_episode_CPU_preflight_v1.json', {
        'complete_episode_verified': True, 'actual_segments': 24, 'actor_rerun': False,
        'manifest_sha256': p.sha(O / 'manifest.json'), 'optimizer_steps': 0})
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
    owned = p.identity(ops, m['unit'], allowed, invocation=p._returned_invocation(m['unit'], inner['stderr']))
    owned['allowed_cmdlines'] = allowed
    assert str(owned['main_pid']) == json.loads(result.stdout)['main_pid_at_launch']
    p.create(O / 'parent_owned_v1.json', owned)
    print(json.dumps({'launched_once': True, 'actual_complete_episode': True,
                      'segments': 24, 'original_owner': owned}))

if __name__ == '__main__':
    main()
