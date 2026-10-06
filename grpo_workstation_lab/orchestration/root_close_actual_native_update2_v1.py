"""ROOT close of the completed original UPDATE2; never stops a live worker."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import stat
import subprocess
from types import SimpleNamespace

import launch_resum_native_K6_restore_parent_v3 as restore
import qatservicev90_eval_parent_support_v1 as owned

ROOT, LAB = restore.R, restore.G
OUT = LAB / 'experiments/RESUMNATIVEK6UPDATE2'


def link(path):
    return {'path': str(path), 'sha256': owned.sha(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    if not parser.parse_args().execute:
        print(json.dumps({'status': 'future_completed_update2_close_only',
            'service_actions': 0, 'lease_mutations': 0}))
        return
    owner = restore.c.load(OUT / 'parent_owned_v1.json')
    if (owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) != (
            277469, 3279963, '2168fbae5d7a47309449f0bc5f629967'):
        raise RuntimeError('Exact originally launched UPDATE2 owner required')
    export = OUT / 'updated'
    metadata = restore.c.load(export / 'training_state.json')
    if (metadata['updates_completed'], metadata['source_policy_version'], metadata['policy_version']) != (
            2, 'native-p1', 'native-p2'):
        raise RuntimeError('Actual genuine second update required')
    if metadata['applied_prepared_sha256'] != [
            '36f3212c4ed74288059271970b895403b82f263d3899f4c4af38de691982dd01',
            '7015d914e6a9c145c3510bec0c3bf5d0a93128117c6c95d95571f110e17fccfe']:
        raise RuntimeError('Original two fresh groups must be consumed exactly once')
    args = SimpleNamespace(execute=False, parent_packet_sha='8a8c10a7535f52866433286027382ece03894cf07b602545dc78c28e09db73dc',
        id='RESUMNATIVEK6RESTOREV6P2', update=export,
        restore_review={'path': str(LAB / 'reports/resum_native_K6_V6_restore_v1_independent_source_review.json'),
            'sha256': '9875992770071344196d5466ac31fc45a06c4d46461a1df9a420b3fcf55465b5'},
        V6_review={'path': str(LAB / 'reports/PP1_three_actor_K6_v1_independent_source_review.json'),
            'sha256': '7156f7c4889b629d4aacba15151bd4d0a6f68c40500a10871aace3b0ee3ddbb2'},
        first_cycle={'path': str(LAB / 'reports/actual_strict_native_K6_update_export_sync_resume_cycle_v1.json'),
            'sha256': '5aaf608883fd2cebadec3284134eb505bd5fd36bf6f330506c49dc50c18d7ace'})
    future_manifest, ready = restore.build(args)
    if ready['CUDA_initialized'] is not False:
        raise RuntimeError('Original CPU export/native/all6/source preflight initialized CUDA')
    rows = {str(rank): restore.c.load(export / f'update-rank{rank}.json') for rank in range(6)}
    for rank, row in rows.items():
        if not (row['rank'] == int(rank) and row['optimizer_steps'] == 1
                and row['rounds'] == row['real_segments'] == len(row['losses']) == 24
                and row['invocation_id'] == owner['invocation_id']
                and row['worker_cgroup'] == '0::' + owner['control_group']
                and row['maximum_real_segment_tokens'] == 9896
                and math.isfinite(row['grad_norm']) and row['grad_norm'] > 0
                and (row['parity']['calls'], row['parity']['actions'], row['parity']['nonempty_compaction_intervals']) == (144, 61663, 12)):
            raise RuntimeError('Exact actual all6 complete update/coverage identity differs')
    ops = owned.Ops()
    terminal = owned.terminal_owned(ops, owner)
    props = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    if props.returncode or dict(line.split('=', 1) for line in props.stdout.splitlines()) != {
            'Result': 'success', 'ExecMainStatus': '0'}:
        raise RuntimeError('Original actual update unit must terminate successfully')
    if any(ops.start_ticks(row['worker_pid']) == row['worker_start_ticks'] for row in rows.values()):
        raise RuntimeError('An original update worker remains live')
    selected = set(restore.c.load(OUT / 'manifest.json')['resource_request']['gpu_uuids'])
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    if any(line.split(',')[0].strip() in selected for line in apps.splitlines()):
        raise RuntimeError('Selected GPU processes remain after exact natural terminal')
    terminal_path = OUT / 'root_actual_terminal_before_fresh_restore_v1.json'
    owned.create(terminal_path, {'kind': 'ROOT_actual_native_update2_natural_terminal_v1',
        'UTC': datetime.now(timezone.utc).isoformat(), 'original_owner': owner, 'actual_terminal': terminal,
        'all_original_workers_gone': True, 'selected_GPU_apps_absent': True, 'service_actions': 0,
        'actual_published_checkpoint_unchanged': True, 'source_sha256': owned.sha(Path(__file__))})
    state_path = LAB / 'orchestration/state.json'
    with (LAB / 'orchestration/lease.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = restore.c.load(state_path)
        def matches(row):
            return row.get('id') == OUT.name and row.get('unit') == owner['unit'] and row.get('main_pid_at_launch') == str(owner['main_pid'])
        leases = [row for row in state['leases'] if matches(row)]
        if len(leases) != 1 or leases[0]['state_at_launch'] != 'active':
            raise RuntimeError('Exact single active UPDATE2 lease required')
        leases[0].update(state_at_launch='ended', ended=True, ended_utc=datetime.now(timezone.utc).isoformat(),
            terminal_proof=str(terminal_path), terminal_proof_sha256=owned.sha(terminal_path))
        state['active_lab_jobs'] = [row for row in state['active_lab_jobs'] if not matches(row)]
        temporary = state_path.with_name('state.native_update2_close_v1.tmp')
        with temporary.open('x') as stream:
            json.dump(state, stream, indent=2, sort_keys=True); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.chmod(temporary, stat.S_IMODE(state_path.stat().st_mode)); os.replace(temporary, state_path)
    registry = restore.update.REGISTRY
    registry_snapshot = OUT / 'root_actual_update_registry_at_export_v1.json'
    owned.create(registry_snapshot, restore.c.load(registry))
    pins = dict(future_manifest['source_sha256'])
    registry_digest = pins.pop(str(registry.relative_to(ROOT)))
    if owned.sha(registry_snapshot) != registry_digest:
        # create() formats JSON; preserve the actual lookup hash separately.
        if restore.c.load(registry_snapshot) != restore.c.load(registry):
            raise RuntimeError('Actual verified registry snapshot differs')
    pins[str(registry_snapshot.relative_to(ROOT))] = owned.sha(registry_snapshot)
    proof = OUT / 'root_actual_complete_update_export_v1.json'
    owned.create(proof, {'kind': 'ROOT_actual_native_update2_export_phase_v1', 'status': 'pass_update_export_only',
        'UTC': datetime.now(timezone.utc).isoformat(), 'current_boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'actual_optimizer_updates': 2, 'fresh_all6_resume_verified': False,
        'adapter_tensor_sha256': metadata['adapter_sha256'], 'actual_original_restore_CPU_preflight': ready,
        'rank_update_reports': {rank: link(export / f'update-rank{rank}.json') for rank in rows},
        'actual_backward_max_seconds': max(row['backward_seconds'] for row in rows.values()),
        'terminal': link(terminal_path), 'mutable_registry_observed_at_verification': {
            'path': str(registry), 'sha256_at_verification': registry_digest, 'saved_semantic_snapshot': link(registry_snapshot),
            'later_append_is_not_an_immutable_source_file': True},
        'source_and_raw_proofs': {**pins,
            str(terminal_path.relative_to(ROOT)): owned.sha(terminal_path), str(Path(__file__).relative_to(ROOT)): owned.sha(Path(__file__))}})
    print(json.dumps({'status': 'actual_update2_export_closed', 'phase': link(proof), 'fresh_all6_resume_verified': False}), flush=True)


if __name__ == '__main__':
    main()
