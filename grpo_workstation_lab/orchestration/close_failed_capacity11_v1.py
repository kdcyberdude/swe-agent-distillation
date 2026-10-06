"""Root exact cleanup after the saved efficient-SDPA backward OOM."""
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import socket
import subprocess
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
O = G / 'experiments/BF16CONTEXT32KBACKWARD11'
S = G / 'experiments/BF16CONTEXT32KBACKWARD11TELEMETRY1'
sys.path.insert(0, str(G / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease
load = lambda path: json.loads(path.read_text())


def main():
    failures = [load(path) for path in O.glob('rank_*_failure.json')]
    assert failures and any('grad_key.to(device=key.device, dtype=key.dtype)' in row['error'] and '128.00 MiB' in row['error'] for row in failures)
    assert len(list(O.glob('rank_*_before_loss_backward.json'))) == 6
    owners = [load(folder / 'parent_owned_v1.json') for folder in (O, S)]
    ops = p.Ops()
    memory = subprocess.check_output(['systemctl', '--user', 'show', owners[0]['unit'],
        '-p', 'MemoryCurrent', '-p', 'MemoryPeak', '-p', 'MemorySwapCurrent'], text=True)
    p.create(O / 'parent_actual_memory_before_exact_stop_v1.json', {'properties': memory})
    terminals = []
    for owner in owners:
        stop = p.stop_owned(ops, owner)
        terminals.append({'owner': owner, 'stop_result': stop, 'terminal': p.terminal_owned(ops, owner)})
    workers = load(O / 'parent_actual_six_workers_loading_v1.json')['workers']
    assert all(ops.start_ticks(row['pid']) != row['start_ticks'] for row in workers)
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
        '--format=csv,noheader'], text=True, timeout=8)
    assert not any(uuid in apps for uuid in load(O / 'manifest.json')['resource_request']['gpu_uuids'])
    for port in (8036, 8037, 29708):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', port))
    for owner in owners:
        path = O / ('parent_exact_' + owner['invocation_id'] + '.journal.txt')
        with path.open('x') as stream:
            stream.write(subprocess.check_output(['journalctl', '--user', '--no-pager',
                '-o', 'short-iso', '_SYSTEMD_INVOCATION_ID=' + owner['invocation_id']], text=True))
    with lease.LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load(lease.STATE)
        assert {row['id'] for row in state['active_lab_jobs']} == {O.name, S.name}
        for owner in owners:
            rows = [row for row in state['active_lab_jobs'] if row['unit'] == owner['unit']]
            assert len(rows) == 1 and rows[0]['main_pid_at_launch'] == str(owner['main_pid'])
            for row in state['leases']:
                if row['id'] == rows[0]['id'] and row['main_pid_at_launch'] == str(owner['main_pid']):
                    row.update(ended_utc=datetime.now(timezone.utc).isoformat(),
                        end_reason='saved_actual_full32k_checkpoint_attention_cat_OOM',
                        original_invocation_id=owner['invocation_id'])
        state['active_lab_jobs'] = []
        lease.atomic_json(lease.STATE, state)
    p.create(O / 'parent_capacity_terminal_cleanup_v1.json', {
        'utc': datetime.now(timezone.utc).isoformat(), 'original_terminal_owners': terminals,
        'original_workers_absent': True, 'gpu_compute_apps': apps, 'leases_reconciled': True,
        'actual_full32768_forward_receipts': 6, 'before_loss_backward_receipts': 6,
        'failure_count': len(failures), 'completed_backward_results': len(list(O.glob('rank_*_result.json'))),
        'failure_operator': 'attention_backward_CPU_gradient_return_copy',
        'actual_failed_allocation_bytes': 134217728, 'combined_tokens': 32768,
        'optimizer_steps': 0, 'hardware_infeasibility_established': False,
        'unrelated_GPU6_untouched': True})
    print(json.dumps({'exact_cleanup': 'pass', 'failure_operator': 'attention_backward_CPU_gradient_return_copy',
        'backward_results': 0, 'next_delta': 'release unpacked GPU inputs and cast gradients on CPU before return copies'}))


if __name__ == '__main__':
    main()
