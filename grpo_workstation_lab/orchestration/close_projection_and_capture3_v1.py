"""Reconcile only two terminal original invocations; preserve the loaded actor."""
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease

load = lambda path: json.loads(path.read_text())

def main():
    probe = G / 'experiments/NATURAL17OPROJECTIONSHAPEV1'
    capture = G / 'experiments/REAL5K6CAPTUREV3'
    rows = [load(probe / f'rank_{i}_result.json') for i in range(3)]
    assert all(row['native_row0_reproduction_established'] and
               row['checks']['same_shape_repeat_row0']['exact_equal'] and
               row['checks']['reduction_false_full_vs_midpoint_row0']['exact_equal']
               for row in rows)
    group = load(capture / 'group/group_real5_v1.json')
    episode = load(capture / 'group/attempt_00_seed_2026092900/result.json')
    assert group['status'] == 'incomplete' and episode['status'] == 'complete'
    assert episode['model_calls'] == 24 and episode['verification']['resolved'] is True
    assert not subprocess.check_output(['docker', 'ps', '-q', '--no-trunc'], text=True, timeout=8).strip()
    ops = p.Ops()
    owners = [load(folder / 'parent_owned_v1.json') for folder in (probe, capture)]
    terminals = []
    for folder, owner in zip((probe, capture), owners):
        stop = p.stop_owned(ops, owner)
        terminal = p.terminal_owned(ops, owner)
        terminals.append({'owner': owner, 'stop_result': stop, 'terminal': terminal})
        with (folder / 'parent_original_invocation.journal.txt').open('x') as stream:
            stream.write(subprocess.check_output(['journalctl', '--user', '--no-pager', '-o',
                'short-iso', '_SYSTEMD_INVOCATION_ID=' + owner['invocation_id']], text=True))
    assert all(ops.start_ticks(row['worker_pid']) != row['worker_start_ticks'] for row in rows)
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                   '--format=csv,noheader'], text=True, timeout=8)
    assert not any(uuid in apps for uuid in load(probe / 'manifest.json')['resource_request']['gpu_uuids'])
    service = load(G / 'experiments/QATSERVICEV92/parent_owned_v1.json')
    p.identity(ops, service['unit'], service['allowed_cmdlines'], invocation=service['invocation_id'])
    now = datetime.now(timezone.utc).isoformat()
    with lease.LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load(lease.STATE)
        for folder, owner in zip((probe, capture), owners):
            active = [row for row in state['active_lab_jobs'] if row['unit'] == owner['unit']]
            assert len(active) == 1 and active[0]['main_pid_at_launch'] == str(owner['main_pid'])
            for row in state['leases']:
                if row['unit'] == owner['unit'] and row['main_pid_at_launch'] == str(owner['main_pid']):
                    row.update(ended_utc=now, original_invocation_id=owner['invocation_id'],
                        end_reason='native_projection_discriminator_complete' if folder == probe
                        else 'completed_episode_posthoc_terminal_semantics_rejected')
        units = {owner['unit'] for owner in owners}
        state['active_lab_jobs'] = [row for row in state['active_lab_jobs'] if row['unit'] not in units]
        lease.atomic_json(lease.STATE, state)
    p.create(probe / 'parent_terminal_cleanup_v1.json', {
        'utc': now, 'original_terminal_owner': terminals[0], 'original_workers_absent': True,
        'leases_reconciled': True, 'actual_results_sha256': {
            f'rank_{i}_result.json': p.sha(probe / f'rank_{i}_result.json') for i in range(3)},
        'actor_service_preserved_original_owner': service, 'optimizer_steps': 0})
    p.create(capture / 'parent_terminal_cleanup_v1.json', {
        'utc': now, 'original_terminal_owner': terminals[1], 'leases_reconciled': True,
        'Docker_absent': True, 'episode_completed_but_join_invalid': True,
        'result_sha256': p.sha(capture / 'group/attempt_00_seed_2026092900/result.json'),
        'group_sha256': p.sha(capture / 'group/group_real5_v1.json'),
        'actor_service_preserved_original_owner': service, 'K6_complete': False, 'optimizer_steps': 0})
    p.create(G / 'reports/native_o_projection_shape_actual_readout_v1.json', {
        'utc': now, 'three_4090_native_first8_witnesses_exact': True,
        'same_frozen_weight_and_identical_row0_input': True, 'same_shape_repeat_exact': True,
        'default_full_mid_changed_values': [row['checks']['full_vs_midpoint_row0']['changed_values'] for row in rows],
        'default_full_mid_max_abs': [row['checks']['full_vs_midpoint_row0']['max_abs'] for row in rows],
        'reduction_false_full_mid_exact': True, 'full_policy_qualified': False,
        'scope': 'Real native row zero; other rows are synthetic repetitions. Operator finding only.',
        'raw_result_sha256': {str((probe / f'rank_{i}_result.json').relative_to(R)):
            p.sha(probe / f'rank_{i}_result.json') for i in range(3)}, 'optimizer_steps': 0})
    print(json.dumps({'original_terminal_leases_reconciled': True,
                      'native_projection_precision_control_exact': True,
                      'completed_episode_preserved': True, 'actor_original_invocation': service['invocation_id']}))

if __name__ == '__main__':
    main()
