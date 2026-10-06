"""Root recovery of the interrupted allocator trial; preserve and relaunch once."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease
load = lambda path: json.loads(path.read_text())
O = G / 'experiments/BF16CONTEXT32KBACKWARD8'


def main():
    assert not list(O.glob('rank_*_model_loaded_awaiting_review.json'))
    assert not list(O.glob('rank_*_failure.json')) and not list(O.glob('rank_*_result.json'))
    old_boot = load(G / 'experiments/BF16CONTEXT32KBACKWARD6/parent_capacity_terminal_cleanup_v1.json')['current_boot_id']
    current_boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip().replace('-', '')
    assert old_boot != current_boot
    latest = load(O / 'heartbeat.json')
    boot_started = time.time() - float(Path('/proc/uptime').read_text().split()[0])
    assert datetime.fromisoformat(latest['utc']).timestamp() < boot_started
    ops = p.Ops()
    observations = []
    for folder in (O, G / 'experiments/BF16CONTEXT32KBACKWARD8TELEMETRY1'):
        owner = load(folder / 'parent_owned_v1.json')
        terminal = p.terminal_owned(ops, owner)
        observations.append({'owner': owner, 'terminal': terminal})
    workers = load(O / 'parent_actual_six_workers_loading_v1.json')['workers']
    assert all(ops.start_ticks(row['pid']) != row['start_ticks'] for row in workers)
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
        '--format=csv,noheader'], text=True, timeout=8)
    assert not any(uuid in apps for uuid in load(O / 'manifest.json')['resource_request']['gpu_uuids'])
    for port in (8036, 8037, 29703, 29704):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', port))
    with (O / 'parent_actual_boot_history_v1.txt').open('x') as stream:
        stream.write(subprocess.check_output(['journalctl', '--list-boots', '--no-pager'], text=True))
    with (O / 'parent_original_boot_terminal_journal_v1.txt').open('x') as stream:
        stream.write(subprocess.check_output(['journalctl', '-b', old_boot, '--no-pager',
            '-o', 'short-iso', '-n', '100'], text=True))
    with lease.LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load(lease.STATE)
        assert {row['id'] for row in state['active_lab_jobs']} == {O.name, O.name+'TELEMETRY1'}
        for item in observations:
            owner = item['owner']
            rows = [row for row in state['active_lab_jobs'] if row['unit'] == owner['unit']]
            assert len(rows) == 1 and rows[0]['main_pid_at_launch'] == str(owner['main_pid'])
            for row in state['leases']:
                if row['id'] == rows[0]['id'] and row['main_pid_at_launch'] == str(owner['main_pid']):
                    row.update(ended_utc=datetime.now(timezone.utc).isoformat(),
                        end_reason='observed_host_reboot_during_loading_no_allocator_conclusion',
                        original_invocation_id=owner['invocation_id'], original_boot_id=old_boot)
        state['active_lab_jobs'] = []
        lease.atomic_json(lease.STATE, state)
    p.create(O / 'parent_capacity_terminal_cleanup_v1.json', {
        'utc': datetime.now(timezone.utc).isoformat(), 'original_terminal_owners': observations,
        'original_workers_absent': True, 'gpu_compute_apps': apps, 'leases_reconciled': True,
        'old_boot_id': old_boot, 'current_boot_id': current_boot,
        'last_actual_heartbeat': latest, 'completed_backward_results': 0, 'model_loaded_receipts': 0,
        'outcome': 'host_interruption_during_loading_no_capacity_conclusion',
        'allocator_trial_conclusion': 'none; model loading incomplete at host interruption',
        'optimizer_steps': 0, 'unrelated_GPU6_untouched': True})
    template = G / 'orchestration/prepare_launch_capacity8_allocator_v1.py'
    target = G / 'orchestration/prepare_launch_capacity9_allocator_v1.py'
    text = template.read_text()
    for old, new in (('BACKWARD8', 'BACKWARD9'), ('BACKWARD7', 'BACKWARD8'),
            ('backward_v8', 'backward_v9'), ('backward_v7', 'backward_v8'),
            ('29703', '29704'), ('29702', '29703')):
        text = text.replace(old, new)
    text = text.replace("cleanup['failure_operator'] == 'at::native::_efficient_attention_backward'",
        "cleanup['outcome'] == 'host_interruption_during_loading_no_capacity_conclusion'")
    text = text.replace("manifest['command'].insert(1, 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True')",
        "assert 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True' in manifest['command']")
    text = text.replace("cleanup['failure_operator']", "cleanup['outcome']")
    text = text.replace("packet = load(O7 / 'candidate_package.json')", """packet = load(O7 / 'candidate_package.json')
    packet['model_full_hash_proof_path'] = 'grpo_workstation_lab/experiments/BF16CONTEXT32KBACKWARD2/parent_actual_full_model_hash_v1.json'
    packet['model_full_hash_proof_sha256'] = p.sha(R / packet['model_full_hash_proof_path'])""")
    text = text.replace("'Allocator-only experiment: expandable_segments:True. Same factory6/attention5/norm5/loss/BF16/32768 math; previous efficient SDPA backward512MiBOOM with1.29GiB reserved unallocated.'",
        "'Resume interrupted allocator-only trial under a new original owner. Prior attempt8 never completed loading; source/math/allocator unchanged.'")
    with target.open('x') as stream:
        stream.write(text)
    import prepare_launch_capacity9_allocator_v1 as prepared
    prepared.main()


if __name__ == '__main__':
    main()
