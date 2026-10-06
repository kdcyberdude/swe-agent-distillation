"""One genuine worst-segment precision pair while K6 collection continues."""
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
import genuine_episode_segment23_precision_pair_v1 as entry
load = lambda path: json.loads(path.read_text())
O = G / 'experiments/GENUINEEPISODEWORLD3REPLAY2'

def main():
    old = G / 'experiments/BF16ACTORCOMPILEDGELUGPU2'
    rows = [load(old / f'rank_{i}_result.json') for i in range(3)]
    assert all(row['comparisons']['compiled_vs_FP32_single_round']['exact_equal'] for row in rows)
    owner = load(old / 'parent_owned_v1.json')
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
                    original_invocation_id=owner['invocation_id'], end_reason='actual_compiled_GELU_primitive_complete')
        state['active_lab_jobs'] = [row for row in state['active_lab_jobs'] if row['unit'] != owner['unit']]
        lease.atomic_json(lease.STATE, state)
    p.create(old / 'parent_terminal_cleanup_v1.json', {'original_owner': owner, 'stop_result': stop,
        'terminal': terminal, 'leases_reconciled': True, 'original_workers_absent': True, 'optimizer_steps': 0})
    candidate = G / 'reports/genuine_episode_segment23_precision_pair_v1_focused_CPU_packet.json'
    c = load(candidate)
    assert p.sha(candidate) == 'c901a2194618ad61f6b9a0d4d67e01ec8f2e6896276417405042c68538502772'
    m = load(G / 'experiments/GENUINEEPISODEWORLD3REPLAY1/manifest.json')
    m.update(id=O.name, unit='grpo-lab-genuineepisodeworld3replay2.service',
        paired_segment_index=23, paired_allow_bf16_reduced_precision_reduction=[True, False],
        measurement='One complete real segment23/all935 actions, original and precisionFalse in one load; no update.')
    m['source_sha256'].update(c['source_sha256'])
    for path in (candidate, Path(__file__)):
        m['source_sha256'][str(path.relative_to(R))] = p.sha(path)
    m['resource_request'].update(artifact_root=str(O), ports=[29713], timeout_seconds=900, timeout_stop_seconds=30)
    m['command'] = ['/usr/bin/env', '--chdir=' + str(R), 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
        'QAT_LAB_GPU_LEASE=1', 'CUDA_DEVICE_ORDER=PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES=2,3,4',
        'OMP_NUM_THREADS=4', 'MKL_NUM_THREADS=4', str(R / 'benchmarks/.venv/bin/torchrun'),
        '--nproc-per-node=3', '--max-restarts=0', '--master-addr=127.0.0.1', '--master-port=29713',
        str(G / 'adapters/genuine_episode_segment23_precision_pair_v1.py'), '--manifest', str(O / 'manifest.json')]
    O.mkdir()
    p.create(O / 'manifest.json', m)
    entry.preflight(O / 'manifest.json')
    live = [row for row in load(lease.STATE)['leases'] if ops.show(row['unit'])['ActiveState'] in ('active', 'activating')]
    ram = 108 + sum(row['host_ram_peak_gib_estimate'] + row['host_ram_reserve_gib'] for row in live)
    cpu = 12 + sum(row['cpu_threads'] for row in live)
    assert ram < 214.95 and cpu <= os.cpu_count()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 29713))
    p.create(O / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(O / 'manifest.json'), 'aggregate_RAM_GiB': ram,
        'aggregate_CPU': cpu, 'optimizer_steps': 0})
    result = subprocess.run(['/usr/bin/python3', str(G / 'orchestration/lease_run_parallel_v1.py'),
        str(O / 'manifest.json')], capture_output=True, text=True, timeout=45)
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
    print(json.dumps({'launched_once': True, 'one_load_two_genuine_forwards': True,
                      'original_owner': owned, 'aggregate_RAM_GiB': ram}))

if __name__ == '__main__':
    main()
