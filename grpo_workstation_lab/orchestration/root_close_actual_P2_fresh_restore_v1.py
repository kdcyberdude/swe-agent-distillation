"""ROOT verify and close naturally finished p2 fresh resume; no service signals."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess

import qatservicev90_eval_parent_support_v1 as owned

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
OUT = LAB / 'experiments/RESUMNATIVEK6RESTOREV6P2'


def load(path):
    return json.loads(path.read_text())


def link(path):
    return {'path': str(path), 'sha256': owned.sha(path)}


def main():
    owner, manifest = load(OUT / 'parent_owned_v1.json'), load(OUT / 'manifest.json')
    if (owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) != (
            311405, 3786754, '83100206ee664a7a8b2401b2e66eca00'):
        raise RuntimeError('Exact original p2 fresh resume owner required')
    rows = {str(rank): load(OUT / f'rank_{rank}_result.json') for rank in range(6)}
    hardware = load(LAB / 'inventory/hardware.json')['gpus']
    for rank, row in rows.items():
        if not (row['status'] == 'restore_only_full_genuine_segment_complete' and row['rank'] == int(rank)
                and row['cuda_local_rank'] == int(rank) and row['uuid'] == hardware[int(rank)]['uuid']
                and row['invocation_id'] == owner['invocation_id']
                and row['manifest_sha256'] == owned.sha(OUT / 'manifest.json')
                and row['source_sha256'] == manifest['source_sha256']
                and row['adapter_sha256'] == 'eaa8cc86b113fa24361a135ca497edc3091a92e1312e79d12c5c0887a3ad462c'
                and row['optimizer_steps'] == 0 and row['optimizer_admission'] is False
                and row['updates_completed_unchanged'] == 2 and row['CPU_CUDA_RNG_exact'] is True
                and row['exported_vs_restored_scores_exact'] is True and row['frozen_base_sentinels_unchanged'] is True
                and row['optimizer_state']['tensor_count'] > 0 and set(row['optimizer_state']['optimizer_step_values']) == {2.}
                and row['input_tokens'] == 1566 and row['sampled_actions'] == len(row['sampled_action_scores']) == 264
                and row['evaluation_source']['full_segment'] is True
                and row['evaluation_source']['prepared_rollout_index'] == row['evaluation_source']['segment_index'] == 0
                and row['consumed_prepared_sha256'] == '7015d914e6a9c145c3510bec0c3bf5d0a93128117c6c95d95571f110e17fccfe'
                and not (OUT / f'rank_{rank}_failure.json').exists()):
            raise RuntimeError('Actual all6 p2 full-state fresh resume evidence differs')
    if len({(r['worker_pid'], r['worker_start_ticks']) for r in rows.values()}) != 6:
        raise RuntimeError('Six distinct fresh workers required')
    ops = owned.Ops(); terminal = owned.terminal_owned(ops, owner)
    properties = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    if properties.returncode or dict(line.split('=', 1) for line in properties.stdout.splitlines()) != {
            'Result': 'success', 'ExecMainStatus': '0'}:
        raise RuntimeError('Actual fresh resume must terminate successfully')
    if any(ops.start_ticks(r['worker_pid']) == r['worker_start_ticks'] for r in rows.values()):
        raise RuntimeError('A saved fresh resume worker is still live')
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    if any(line.split(',')[0].strip() in set(manifest['resource_request']['gpu_uuids']) for line in apps.splitlines()):
        raise RuntimeError('Selected GPU processes remain after natural resume terminal')
    proof = OUT / 'root_actual_terminal_before_matched_cycle_v1.json'
    owned.create(proof, {'kind': 'ROOT_actual_P2_fresh_restore_natural_terminal_v1',
        'UTC': datetime.now(timezone.utc).isoformat(), 'original_owner': owner, 'actual_terminal': terminal,
        'all_original_workers_gone': True, 'selected_GPU_apps_absent': True, 'service_actions': 0,
        'source_sha256': owned.sha(Path(__file__))})
    state_path = LAB / 'orchestration/state.json'
    with (LAB / 'orchestration/lease.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX); state = load(state_path)
        def matches(row):
            return row.get('id') == OUT.name and row.get('unit') == owner['unit'] and row.get('main_pid_at_launch') == str(owner['main_pid'])
        leases = [row for row in state['leases'] if matches(row)]
        if len(leases) != 1 or leases[0]['state_at_launch'] != 'active':
            raise RuntimeError('Exact single active fresh p2 resume lease required')
        leases[0].update(state_at_launch='ended', ended=True, ended_utc=datetime.now(timezone.utc).isoformat(),
            terminal_proof=str(proof), terminal_proof_sha256=owned.sha(proof))
        state['active_lab_jobs'] = [row for row in state['active_lab_jobs'] if not matches(row)]
        temporary = state_path.with_name('state.P2_restore_close_v1.tmp')
        with temporary.open('x') as stream:
            json.dump(state, stream, indent=2, sort_keys=True); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.chmod(temporary, stat.S_IMODE(state_path.stat().st_mode)); os.replace(temporary, state_path)
    pins = dict(manifest['source_sha256'])
    registry = Path(manifest['original_update_registry'])
    expected_registry_sha = pins.pop(str(registry.relative_to(ROOT)))
    snapshot = OUT / 'root_actual_update_registry_at_restore_v1.json'
    data = registry.read_bytes()
    if owned.sha(registry) != expected_registry_sha:
        raise RuntimeError('Actual original registry changed since fresh restore admission')
    with snapshot.open('xb') as stream:
        stream.write(data)
    pins[str(snapshot.relative_to(ROOT))] = owned.sha(snapshot)
    for path in [OUT / 'manifest.json', OUT / 'parent_owned_v1.json', proof, Path(__file__),
            *[OUT / f'rank_{rank}_result.json' for rank in range(6)]]:
        pins[str(path.relative_to(ROOT))] = owned.sha(path)
    summary = LAB / 'reports/actual_second_native_update_export_fresh_resume_v1.json'
    owned.create(summary, {'kind': 'ROOT_actual_second_native_update_export_fresh_resume_v1', 'status': 'pass',
        'UTC': datetime.now(timezone.utc).isoformat(), 'current_boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'campaign_training_iterations_complete': 2, 'campaign_optimizer_updates_complete': 2,
        'export': str(LAB / 'experiments/RESUMNATIVEK6UPDATE2/updated'),
        'adapter_tensor_sha256': rows['0']['adapter_sha256'], 'policy_version': 'native-p2',
        'all6_fresh_resume_exact': True, 'fresh_resume_optimizer_steps': 0,
        'full_first_original_call_tokens': 1566, 'full_first_original_call_actions': 264,
        'actual_fresh_resume_max_seconds': max(r['elapsed_seconds'] for r in rows.values()),
        'update_export_phase': link(LAB / 'experiments/RESUMNATIVEK6UPDATE2/root_actual_complete_update_export_v1.json'),
        'mutable_registry_original_lookup': {'path': str(registry), 'sha256_at_verification': expected_registry_sha, 'immutable_byte_snapshot': link(snapshot)},
        'source_and_raw_proofs': dict(sorted(pins.items())), 'serving_p2_native_sync_pending': True,
        'half_elapsed_verified': False, 'remaining_training_iterations': 4})
    print(json.dumps({'status': 'actual_second_update_and_fresh_resume_pass', 'summary': link(summary),
        'campaign_training_iterations_complete': 2, 'campaign_optimizer_updates_complete': 2}), flush=True)


if __name__ == '__main__':
    main()
