"""ROOT-only natural CURRENT update closure; default dry performs no live query."""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import stat

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
IDENTITIES = {'RESUMNATIVEK6UPDATECURRENTBASE1': 'baseline', 'RESUMNATIVEK6UPDATECURRENTFAST1': 'candidate'}
PACKET = {'path': str(LAB / 'reports/native_CURRENT_shared_MLP_stream_v1_CPU_candidate.json'),
    'sha256': '668b9d14d6b0d67e4c6986663f34bcb50a57cb89c33251a16e30c2e85316cb46'}
GROUP5 = '7915dc29b6a4bfff31aa2e4d42e7782861f341aa9f423fda02819a19d099f992'
P4 = LAB / 'experiments/RESUMNATIVEK6UPDATE4/updated'
P4_METADATA_SHA = '4b48d4ebef3bc4d76b6f8996d16e7a1029c08b9d8b5d734c65a9079868e9b7e4'
COUNTS = (24, 24, 23, 23, 23, 23)
TERMINAL = 'root_actual_terminal_before_fresh_restore_v1.json'
LEASE = 'root_actual_exact_lease_closed_v1.json'
BASE_CLOSURE = 'root_actual_CURRENT_baseline_before_candidate_v1.json'
PHASE = 'root_actual_complete_update_export_v1.json'


def require(value, message):
    if not value: raise RuntimeError(message)


def load(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def link(path): return {'path': str(path), 'sha256': sha(path)}


def checked(spec):
    require(set(spec) == {'path', 'sha256'} and sha(spec['path']) == spec['sha256'], 'Exact saved link changed')
    return load(spec['path'])


def artifact_path(path):
    path = Path(path).resolve()
    require(path.name in IDENTITIES and path == LAB / 'experiments' / path.name, 'Only exact CURRENT BASE1/FAST1 artifacts admitted')
    return path


def validate_identity(artifact, manifest, owner, admission, release, packet):
    arm = IDENTITIES[artifact.name]
    runtime = manifest['runtime_contract']; profile = runtime['controlled_CURRENT_execution']
    request = manifest['resource_request']
    require(manifest['kind'] == 'native_CURRENT_shared_MLP_stream_controlled_cycle_v1'
        and manifest['id'] == artifact.name and manifest['controlled_arm'] == arm
        and manifest['unit'] == owner['unit'] == 'grpo-lab-' + artifact.name.lower() + '.service'
        and request['artifact_root'] == str(artifact) and request['physical_gpu_indices'] == list(range(6))
        and len(request['gpu_uuids']) == len(set(request['gpu_uuids'])) == 6
        and manifest['production_admission'] is False and manifest['campaign_counter_mutations'] == 0
        and manifest['new_rollouts'] == 0 and manifest['comparison_tolerance'] is None
        and profile['source_packet'] == PACKET and profile['arm'] == arm
        and runtime['kind'] == 'resum_grpo_training_native_value_v6_CURRENT_shared_MLP_stream_v1'
        and runtime['policy_version'] == 'native-p4' and runtime['next_policy_version'] == 'native-p5-controlled-proof'
        and runtime['prepared_sha256'] == GROUP5 and runtime['resume_state_sha256'] == P4_METADATA_SHA
        and runtime['maximum_segment_tokens'] == 32768 and runtime['COMMON_deterministic_algorithms'] is True
        and runtime['COMMON_warn_only'] is False and runtime['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
        and all(manifest['source_sha256'].get(name) == digest for name, digest in packet['source_sha256'].items()),
        'Exact controlled CURRENT manifest/source/runtime/selected GPUs required')
    require(admission['root_authorized_once'] is True and admission['manifest_sha256'] == sha(artifact / 'manifest.json')
        and admission['optimizer_steps_authorized'] == 1 and admission['whole_group_native_current_strict_passed'] is True
        and release['root_authorized_once'] is True and release['manifest_sha256'] == admission['manifest_sha256']
        and release['owner_sha256'] == sha(artifact / 'parent_owned_v1.json')
        and release['invocation_id'] == owner['invocation_id']
        and owner['cmdline'] == manifest['coordinator_command'], 'Exact original parent owner/admission/release binding required')


def validate_rows(metadata, p4, rows, preclips, manifest, owner, packet):
    source = packet['source_sha256']; runtime = manifest['runtime_contract']; arm = manifest['controlled_arm']
    require(set(rows) == set(preclips) == set(map(str, range(6))) and p4['updates_completed'] == 4
        and p4['policy_version'] == 'native-p4' and metadata['updates_completed'] == 5
        and metadata['source_policy_version'] == 'native-p4' and metadata['policy_version'] == 'native-p5-controlled-proof'
        and metadata['applied_prepared_sha256'] == p4['applied_prepared_sha256'] + [GROUP5]
        and len(set(metadata['applied_prepared_sha256'])) == 5
        and metadata['source_sha256'] == source and metadata['runtime_contract'] == runtime
        and metadata['base_sha256'] == p4['base_sha256']
        and metadata['adapter_sha256'] != p4['adapter_sha256']
        and metadata['status'] == 'update_export_reload_complete_gpu_resume_evaluation_still_required'
        and set(metadata['rank_state_sha256']) == set(rows), 'Genuine unchanged P4 history plus one controlled Step5 export required')
    epochs = set()
    for key, row in rows.items():
        rank = int(key); before = preclips[key]; parity = row['parity']
        require(row['rank'] == row['local_rank'] == row['physical_index'] == rank
            and row['gpu_uuid'] == manifest['resource_request']['gpu_uuids'][rank]
            and row['optimizer_steps'] == 1 and row['adapter_sha256'] == metadata['adapter_sha256']
            and row['contract'] == metadata['contract'] and row['source_sha256'] == source and row['runtime_contract'] == runtime
            and row['invocation_id'] == owner['invocation_id'] and row['worker_cgroup'] == '0::' + owner['control_group']
            and row['rounds'] == 24 and row['real_segments'] == len(row['losses']) == COUNTS[rank]
            and row['maximum_real_segment_tokens'] == 8534 and math.isfinite(row['grad_norm']) and row['grad_norm'] > 0
            and math.isfinite(row['backward_seconds']) and row['backward_seconds'] > 0
            and (parity['calls'], parity['actions'], parity['nonempty_compaction_intervals']) == (140, 48238, 12)
            and parity['kind'] == 'resum_grpo_native_current_all_action_audit_v1'
            and parity['strict_native_current_behavior_parity_passed'] is True
            and math.isfinite(parity['mean_abs_error']) and parity['mean_abs_error'] <= .02
            and math.isfinite(parity['max_abs_error']) and parity['max_abs_error'] <= .10
            and parity['mean_limit'] == .02 and parity['max_limit'] == .10
            and set(parity['audit_receipts']) == set(rows), 'All six original complete update/native audit rows required')
        require(before['kind'] == 'native_CURRENT_shared_MLP_stream_preclip_rank_v1'
            and before['rank'] == rank and before['arm'] == arm and before['source_sha256'] == source
            and before['runtime_contract'] == runtime and before['invocation_id'] == owner['invocation_id']
            and before['scope_closed_before_inspection'] is True and before['candidate_optimizer_steps_at_comparison'] == 0
            and len(before['prepared_buffers']) == 240 and len(before['selected_outputs']) == 24
            and set(before['initial_state']) == {'optimizer', 'rng'} and before['initial_state']['rng']['tensor_count'] == 2
            and before['initial_state']['optimizer']['tensor_count'] > 0
            and set(before['initial_state']['optimizer']['optimizer_step_values']) == {4.}
            and all(before[field] == row[field] for field in ('losses', 'grad_norm', 'rounds', 'real_segments', 'parity'))
            and before['diagnostic_gradients']['candidate_gradients_before_clipping'] is True
            and before['diagnostic_gradients']['comparison_tolerance'] is None
            and before['diagnostic_gradients']['named_local_gradients']
            and before['diagnostic_gradients']['baseline_moment_reconstruction_exact_gradient_claim'] is False,
            'All six actual unclipped zero-Step witnesses and nonempty original AdamW4 required')
        if arm == 'candidate':
            require(before['comparison_before_clip']['all_six_ranks_exact_equal'] is True
                and before['comparison_before_clip']['all6_original_objective_forward_packed_state_exact'] is True,
                'Candidate must have passed exact raw/objective/state comparison beforeStep')
        epochs.add((row['worker_pid'], row['worker_start_ticks']))
    require(len(epochs) == 6 and all(pid > 1 and ticks > 0 for pid, ticks in epochs), 'Six distinct actual update worker epochs required')


def natural_terminal(ops, owned, owner):
    # Use the existing terminal predicate before comparing saved invocation evidence.
    terminal = owned.terminal_owned(ops, owner)
    require(terminal['state'] == 'inactive' and terminal['main_pid'] == 0, 'Natural inactive CURRENT owner required')
    outcome = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    properties = dict(line.split('=', 1) for line in outcome.stdout.splitlines() if '=' in line)
    require(outcome.returncode == 0 and properties == {'Result': 'success', 'ExecMainStatus': '0'}, 'Natural successful CURRENT service required')
    return terminal, properties


def require_epochs_and_GPU_apps_gone(ops, owner, rows, manifest, builder=None):
    require(all(ops.start_ticks(row['worker_pid']) != row['worker_start_ticks'] for row in rows.values()), 'Original CURRENT worker epoch remains live')
    if builder is not None:
        require(ops.start_ticks(builder['pid']) != builder['start_ticks'], 'Original packed builder epoch remains live')
    apps = ops.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], timeout=8)
    require(apps.returncode == 0, 'Actual selected GPU app query required')
    selected = set(manifest['resource_request']['gpu_uuids'])
    require(all(line.split(',')[0].strip() not in selected for line in apps.stdout.splitlines() if line.strip()), 'Selected CURRENT GPU apps remain after natural terminal')


def retire_exact_lease(state, artifact, owner, terminal, utc):
    result = copy.deepcopy(state)
    def matches(row):
        return row.get('id') == artifact.name and row.get('unit') == owner['unit'] and row.get('main_pid_at_launch') == str(owner['main_pid'])
    leases = [row for row in result['leases'] if matches(row)]
    require(len(leases) == 1 and leases[0]['state_at_launch'] == 'active'
        and leases[0].get('ended', False) is False, 'Exact one active CURRENT lease required')
    leases[0].update(state_at_launch='ended', ended=True, ended_utc=utc,
        terminal_proof=terminal['path'], terminal_proof_sha256=terminal['sha256'])
    result['active_lab_jobs'] = [row for row in result['active_lab_jobs'] if not matches(row)]
    return result, leases[0]


def rehash_artifacts(artifact, metadata, rows, preclips):
    """ROOT execution only; never called by agent CPU readiness fixtures."""
    receipts = {}
    def verify(path, expected=None):
        path = Path(path).resolve(); require(path.is_relative_to(artifact), 'All actual export/gradient/audit files must remain within exact artifact')
        digest = receipts.get(str(path)) or sha(path)
        require(expected is None or digest == expected, 'Actual saved export/gradient bytes changed')
        receipts[str(path)] = digest
    adapter = load(artifact / 'updated/adapter_manifest.json')
    require(adapter['tensor_sha256'] == metadata['adapter_sha256'] and adapter['adapter_dtype'] == 'bfloat16', 'Original BF16 export adapter manifest differs')
    verify(artifact / 'updated/adapter_model.safetensors', adapter['safetensors_file_sha256'])
    for name in ('training_state.json', 'adapter_manifest.json', 'adapter_config.json'): verify(artifact / 'updated' / name)
    for key, row in rows.items():
        verify(artifact / 'updated' / f'update-rank{key}.json')
        verify(artifact / preclips['0']['arm'] / 'preclip' / f'preclip-rank{key}.json')
        for name, digest in metadata['rank_state_sha256'][key].items():
            require(name in ('optimizer', 'rng'), 'Only original optimizer/RNG state fields admitted')
            verify(artifact / 'updated' / f'{name}-rank{key}.pt', digest)
        require(set(metadata['rank_state_sha256'][key]) == {'optimizer', 'rng'}, 'Both rank optimizer/RNG files required')
        gradient = preclips[key]['diagnostic_gradients']
        require(Path(gradient['path']).resolve() == artifact / preclips['0']['arm'] / 'preclip' / f'gradients-rank{key}.safetensors', 'Exact rank unclipped gradient file required')
        verify(gradient['path'], gradient['sha256'])
        for spec in row['parity']['audit_receipts'].values(): verify(spec['path'], spec['sha256'])
    return receipts


def execute(artifact):
    import qatservicev90_eval_parent_support_v1 as owned
    owner = load(artifact / 'parent_owned_v1.json'); ops = owned.Ops()
    terminal, outcome = natural_terminal(ops, owned, owner)
    manifest = load(artifact / 'manifest.json'); packet = checked(PACKET)
    validate_identity(artifact, manifest, owner, load(artifact / 'parent_admission_v1.json'),
        load(artifact / 'parent_worker_release_v1.json'), packet)
    arm = IDENTITIES[artifact.name]
    compatibility = checked(manifest['original_resume_compatibility'])
    require(compatibility['checkpoint'] == str(P4) and compatibility['training_state'] == {'path': str(P4 / 'training_state.json'), 'sha256': P4_METADATA_SHA}, 'Immutable actual original P4 metadata required')
    p4 = checked(compatibility['training_state']); metadata = load(artifact / 'updated/training_state.json')
    rows = {str(rank): load(artifact / 'updated' / f'update-rank{rank}.json') for rank in range(6)}
    preclips = {str(rank): load(artifact / arm / 'preclip' / f'preclip-rank{rank}.json') for rank in range(6)}
    validate_rows(metadata, p4, rows, preclips, manifest, owner, packet)
    require(all(row['manifest_sha256'] == sha(artifact / 'manifest.json') for row in preclips.values()), 'All six preclip witnesses must bind actual manifest bytes')
    builder = None; released = None
    if arm == 'candidate':
        released = load(artifact / 'shared_backing_released_after_update_v1.json')
        require(released['owner'] == owner and released['owned_children_gone'] is True
            and released['fresh_profile'] == manifest['fresh_execution_profile']
            and 'no_shared_backing' in released['fresh_profile'], 'Actual candidate backing release after all update readers required before closure')
        builder = load(artifact / 'shared_gpu_builder_owned_v1.json')
        require(builder['manifest_sha256'] == sha(artifact / 'manifest.json')
            and builder['invocation_id'] == owner['invocation_id'] and builder['control_group'] == owner['control_group']
            and builder['cmdline'] == manifest['shared_gpu_builder_command'], 'Exact actual owned packed builder receipt required')
    require_epochs_and_GPU_apps_gone(ops, owner, rows, manifest, builder)
    rehashed = rehash_artifacts(artifact, metadata, rows, preclips)
    utc = datetime.now(timezone.utc).isoformat(); helper = link(Path(__file__).resolve())
    terminal_record = {'kind': 'ROOT_actual_CURRENT_update_natural_terminal_v1', 'UTC': utc,
        'original_owner': owner, 'actual_terminal': terminal, 'actual_systemd_outcome': outcome,
        'source_sha256': packet['source_sha256'], 'original_worker_epoch_gone': True, 'selected_GPU_apps_absent': True,
        'raw_artifacts_rehashed': rehashed, 'all6_update_rank': {key: link(artifact / 'updated' / f'update-rank{key}.json') for key in rows},
        'candidate_backing_release': None if released is None else link(artifact / 'shared_backing_released_after_update_v1.json'),
        'actual_optimizer_updates': 5, 'fresh_all6_resume_verified': False,
        'service_actions': 0, 'campaign_counter_mutations': 0, 'closure_helper': helper}
    terminal_path = artifact / TERMINAL
    terminal_link = {'path': str(terminal_path), 'sha256': hashlib.sha256((json.dumps(terminal_record, sort_keys=True, indent=2) + '\n').encode()).hexdigest()}
    state_path = LAB / 'orchestration/state.json'
    with (LAB / 'orchestration/lease.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state, ended = retire_exact_lease(load(state_path), artifact, owner, terminal_link, utc)
        owned.create(terminal_path, terminal_record)
        temporary = state_path.with_name('state.' + artifact.name + '.natural_close_v1.tmp')
        with temporary.open('x') as stream:
            json.dump(state, stream, sort_keys=True, indent=2); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.chmod(temporary, stat.S_IMODE(state_path.stat().st_mode)); os.replace(temporary, state_path)
        owned.create(artifact / LEASE, {'kind': 'ROOT_actual_CURRENT_exact_lease_closed_v1',
            'original_owner': owner, 'ended_lease': ended, 'terminal': terminal_link,
            'campaign_counter_mutations': 0, 'service_actions': 0, 'closure_helper': helper})
    common = {'kind': 'ROOT_actual_CURRENT_update_natural_terminal_v1', 'status': 'pass',
        'phase': 'update_export_only_before_fresh', 'source_sha256': packet['source_sha256'],
        'manifest': link(artifact / 'manifest.json'), 'owner': link(artifact / 'parent_owned_v1.json'),
        'terminal': terminal_link, 'ended_lease': ended, 'lease_close': link(artifact / LEASE),
        'all6_update_rank': terminal_record['all6_update_rank'], 'training_state': link(artifact / 'updated/training_state.json'),
        'original_resume_compatibility': manifest['original_resume_compatibility'],
        'all6_preclip': {key: link(artifact / arm / 'preclip' / f'preclip-rank{key}.json') for key in preclips},
        'closure_helper': helper, 'original_worker_epoch_gone': True, 'selected_GPU_apps_absent': True,
        'raw_gradients_rehashed': True, 'backing_release': terminal_record['candidate_backing_release'],
        'actual_optimizer_updates': 5, 'fresh_all6_resume_verified': False,
        'CURRENT_policy_qualified': False, 'campaign_counter_mutations': 0, 'service_actions': 0}
    owned.create(artifact / PHASE, common)
    closure_path = None
    if arm == 'baseline':
        closure_path = artifact / BASE_CLOSURE
        owned.create(closure_path, {**common, 'kind': 'ROOT_actual_CURRENT_baseline_before_candidate_v1'})
    return {'status': 'actual_CURRENT_update_naturally_closed', 'terminal': link(terminal_path),
        'lease_close': link(artifact / LEASE), 'update_phase': link(artifact / PHASE),
        'baseline_before_candidate': None if closure_path is None else link(closure_path),
        'fresh_all6_resume_verified': False, 'qualification_claimed': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv); artifact = artifact_path(args.artifact)
    result = execute(artifact) if args.execute else {'status': 'CPU_source_ready_natural_closure_only',
        'artifact': str(artifact), 'runtime_actions': 0, 'lease_mutations': 0, 'qualification_claimed': False}
    print(json.dumps(result, sort_keys=True)); return result


if __name__ == '__main__': main()
