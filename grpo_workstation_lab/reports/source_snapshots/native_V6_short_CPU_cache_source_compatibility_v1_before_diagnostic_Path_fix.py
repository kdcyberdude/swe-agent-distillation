"""Exact source/profile qualification and immutable legacy checkpoint readers."""
import os
from pathlib import Path
from types import FunctionType

import single5090_native_policy_export_reader_v3 as legacy_export
import PP1_three_actor_K6_gate_v1 as legacy_gate
import BASE_cache_resolved_control_gate_v1 as control

ROOT, LAB = legacy_gate.ROOT, legacy_gate.LAB
adapter, sha, load = legacy_export.adapter, legacy_export.sha, legacy_export.load
PROFILE = 'V6_short_whole_CPU_packed_cache_head8_v1'
PACKET = LEARNER_PACKET = LAB / 'reports/resum_V6_short_CPU_cache_profile_v1_CPU_candidate.json'
PACKET_KIND = 'resum_V6_short_CPU_cache_profile_v1_CPU_candidate'
REVIEW_KIND = 'resum_V6_short_CPU_cache_profile_v1_independent_source_review'
QUALIFICATION_KIND = 'ROOT_V6_short_CPU_cache_production_qualification_v1'
COMPATIBILITY_KIND = 'native_V6_short_CPU_cache_legacy_resume_compatibility_v1'
FULL_CPU_BYTES, ORIGINAL_CPU_BYTES = 16535715840, 306561024
BASE_POLICY_CHECKPOINT = 'kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2'
MAX_COMBINED, MAX_ACTIONS = 8767, 2032
PEAK_BYTES, RESERVE_BYTES = 160 * 2**30, 32 * 2**30
CONTRACT_DELTA = {'native_cpu_cache_scope': 'conditional_whole_checkpoint_earned_short',
    'native_cpu_cache_limit_bytes': FULL_CPU_BYTES, 'native_storage_profile': PROFILE,
    'native_storage_fallback': 'original_one_current_layer',
    'native_storage_cache_release': 'before_sole_optimizer_step_and_on_failure',
    'native_attention_profile': 'conditional_qualified_short_local_head8_original_long_global_GQA_fallback',
    'native_attention_profile_release': 'before_sole_optimizer_step_and_on_failure'}


def current_boot(): return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def checked(spec):
    legacy_gate.proof.require(isinstance(spec, dict) and set(spec) == {'path', 'sha256'}, 'Exact path/SHA link required')
    return legacy_gate.proof.checked(spec)


def source_pins():
    packet = load(PACKET)
    legacy_gate.proof.require(packet['kind'] == PACKET_KIND and packet['CPU_checks_status'] == 'pass'
        and packet['CUDA_initialized'] is False, 'Exact CPU-qualified storage profile packet required')
    pins = packet['source_sha256']
    legacy_gate.proof.require(all(pins.get(key) == value for key, value in legacy_gate.source_pins().items()),
        'Every unchanged original V6 source must remain pinned')
    for relative, digest in pins.items():
        legacy_gate.proof.require(sha(ROOT / relative) == digest, 'Storage profile source changed: ' + relative)
    return pins


def profile_review(spec):
    review = checked(spec)
    legacy_gate.proof.require(review['kind'] == REVIEW_KIND and review['status'] == 'pass'
        and review['independent_review'] is True and review['source_sha256'] == source_pins()
        and review['reviewed_packet'] == {'path': str(PACKET), 'sha256': sha(PACKET)},
        'Independent exact new source/profile review required')
    return review


def qualified_state_available(spec,policy):
    row=checked(spec)
    if row.get('qualified_current_policy')!=policy:return False
    if policy['version']=='base':return policy['checkpoint']==BASE_POLICY_CHECKPOINT and row.get('base_checkpoint_sha256')==adapter.BASE_SHA
    try:verify_nonzero_capacity(row,policy)
    except (FileNotFoundError,ValueError,KeyError):return False
    return True


def verify_nonzero_capacity(row,state):
    capacity = checked(row['actual_nonzero_policy_capacity'])
    legacy_gate.proof.require(capacity['kind'] == 'ROOT_V6_short_CPU_cache_nonzero_policy_capacity_v1'
        and capacity['status'] == 'pass' and capacity['current_boot_id'] == current_boot()
        and capacity['qualified_current_policy'] == state and capacity['whole_CPU_cache_enabled'] is True
        and capacity['short_local_head8_enabled'] is True and capacity['native_storage_profile']==PROFILE
        and capacity['CPU_cache_limit_bytes'] == FULL_CPU_BYTES and capacity['optimizer_steps'] == 0
        and capacity['maximum_combined_tokens'] == MAX_COMBINED and capacity['maximum_action_tokens'] == MAX_ACTIONS
        and capacity['all_six_actual_forward_backward_pass'] is True
        and capacity['all60_actual_selected_nonzero_adapter_bytes_verified'] is True
        and capacity['COMMON_deterministic_algorithms'] is True and capacity['COMMON_warn_only'] is False
        and capacity['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
        and 0 < capacity['actual_pre_cache_unit_memory_peak_bytes'] <= capacity['actual_unit_memory_peak_bytes'] <= PEAK_BYTES
        and capacity['actual_cgroup_memory_max_bytes'] == PEAK_BYTES + RESERVE_BYTES
        and set(capacity['all6_raw_rank_results']) == set(map(str,range(6))),
        'BASE-state capacity cannot qualify the current nonzero policy')
    cm, co = checked(capacity['manifest']), checked(capacity['parent_owned'])
    legacy_gate.proof.require(cm['unit'] == co['unit'] and cm['qualified_current_policy']==state
        and cm['native_storage_profile']==PROFILE and cm['whole_CPU_cache_enabled'] is True
        and cm['short_local_head8_enabled'] is True and cm['COMMON_deterministic_algorithms'] is True
        and cm['COMMON_warn_only'] is False and cm['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
        and cm['maximum_combined_tokens']==MAX_COMBINED and cm['maximum_action_tokens']==MAX_ACTIONS
        and cm['resource_request']['physical_gpu_indices']==list(range(6))
        and cm['resource_request']['host_ram_peak_gib_estimate']==160
        and cm['resource_request']['host_ram_reserve_gib']==32
        and all(cm['source_sha256'].get(key) == value for key,value in source_pins().items()),
        'Exact actual new-profile nonzero-policy capacity owner/source required')
    exported=checked(capacity['current_export_training_state'])
    directory=Path(capacity['current_export_training_state']['path']).parent
    legacy_gate.proof.require(capacity['current_export_training_state']==cm['current_export_training_state']
        and exported['policy_version']==state['version'] and exported['adapter_sha256']==state['checkpoint']
        and exported['base_sha256']==adapter.BASE_SHA and exported['updates_completed']>0,
        'Actual immutable current nonzero adapter and full-six exported state required')
    configure_actual_export(directory,state['version'],'nonzero-capacity-probe',state['checkpoint'])
    inventory=load(LAB/'inventory/hardware.json')['gpus']; workers=set()
    pins=capacity['source_and_raw_proofs']
    for spec in (capacity['manifest'],capacity['parent_owned'],capacity['current_export_training_state'],*capacity['all6_raw_rank_results'].values()):
        legacy_gate.proof.require(pins.get(str(Path(spec['path']).relative_to(ROOT)))==spec['sha256'],
            'Actual capacity manifest/owner/export/all6 raw closure must be pinned')
    for rank,link in capacity['all6_raw_rank_results'].items():
        raw=checked(link)
        legacy_gate.proof.require(raw['rank']==int(rank) and raw['optimizer_steps']==0
            and raw['status']=='actual_nonzero_policy_combined_capacity_forward_backward_complete'
            and raw['current_boot_id']==current_boot() and raw['manifest_sha256']==capacity['manifest']['sha256']
            and raw['invocation_id']==co['invocation_id'] and raw['source_sha256']==cm['source_sha256']
            and raw['worker_cgroup']=='0::'+co['control_group'] and raw['physical_index']==int(rank)
            and raw['gpu_uuid']==inventory[int(rank)]['uuid']
            and raw['initial_adapter_sha256']==state['checkpoint']
            and raw['initial_optimizer_rng_state_sha256']==exported['rank_state_sha256'][rank]
            and raw['whole_CPU_cache_enabled'] is True and raw['qualified_current_policy']==state
            and raw['short_local_head8_enabled'] is True and raw['native_storage_profile']==PROFILE
            and raw['COMMON_deterministic_algorithms'] is True and raw['COMMON_warn_only'] is False
            and raw['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
            and raw['maximum_combined_tokens']==MAX_COMBINED and raw['maximum_action_tokens']==MAX_ACTIONS
            and raw['all60_actual_selected_nonzero_adapter_bytes_verified'] is True
            and raw['actual_forward_backward_pass'] is True and raw['cache_released_after_backward'] is True
            and raw['actual_unit_memory_peak_bytes']<=capacity['actual_unit_memory_peak_bytes']
            and raw['actual_cgroup_memory_max_bytes']==capacity['actual_cgroup_memory_max_bytes']
            and raw['all_adapter_gradients_finite'] is True and raw['frozen_base_parameters_with_grad']==0,
            'Actual current-policy all6 cache capacity raw proof required')
        workers.add((raw['worker_pid'],raw['worker_start_ticks']))
    legacy_gate.proof.require(len(workers)==6,'Six distinct actual current-policy capacity worker epochs required')
    for relative,digest in pins.items():
        legacy_gate.proof.require(sha(ROOT/relative)==digest,'Actual nonzero capacity source/raw changed')
    return capacity


def qualification_gate(spec):
    row = checked(spec)
    legacy_gate.proof.require(Path(spec['path']).resolve().parent == LAB / 'reports'
        and row['kind'] == QUALIFICATION_KIND and row['status'] == 'pass'
        and row['current_boot_id'] == current_boot() and row['profile'] == PROFILE
        and row['comparison_tolerance'] is None and row['root_short_cache_execution_qualified'] is True
        and row['production_source_packet'] == {'path': str(PACKET), 'sha256': sha(PACKET)},
        'Actual current-boot ROOT short-cache qualification required')
    profile_review(row['independent_profile_source_review'])
    resolved = control.verify(row['actual_control_resolution'])
    legacy_gate.proof.require(resolved['branch_backend']['control_deterministic_algorithms'] is True,
        'Actual all3-pair strict COMMON control required')
    import launch_BASE_cache_matched_cycle_parent_v1 as diagnostic
    actual=diagnostic.verify_complete_cycle(row['actual_matched_complete_cycle'])
    cycle=actual['report'];manifest=actual['manifest'];owner=actual['owner']
    legacy_gate.proof.require(actual['qualified_model_state']=='initial_BASE_seed7_reconstruction_only'
        and actual['qualified_max_combined_tokens']==MAX_COMBINED
        and actual['qualified_max_action_tokens']==MAX_ACTIONS
        and diagnostic.ARMS==('baseline','whole_cpu_cache_short_local_head8'),
        'Only actual full144 combined candidate evidence qualifies; BASE state scope remains explicit')
    inventory=load(LAB/'inventory/hardware.json')['gpus']
    for arm in diagnostic.ARMS:
        for phase in ('update','restore'):
            for rank,raw in actual['arms'][arm]['rows'][phase].items():
                legacy_gate.proof.require(raw['physical_index']==int(rank) and raw['gpu_uuid']==inventory[int(rank)]['uuid']
                    and raw['status']==('diagnostic_update_export_reload_complete' if phase=='update' else 'diagnostic_fresh_restore_complete'),
                    'Actual six physical UUIDs and successful raw phase status required')
    envelope=row['qualified_envelope']
    baseline_memory,candidate_memory=(cycle['arms'][name]['actual_memory'] for name in diagnostic.ARMS)
    legacy_gate.proof.require(envelope=={'maximum_combined_tokens':MAX_COMBINED,'maximum_action_tokens':MAX_ACTIONS,
        'actual_baseline_unit_memory_peak_bytes':baseline_memory['peak_bytes'],
        'actual_candidate_unit_memory_peak_bytes':candidate_memory['peak_bytes'],
        'actual_cgroup_memory_max_bytes':candidate_memory['max_bytes']}
        and type(envelope['actual_baseline_unit_memory_peak_bytes']) is int
        and 0<envelope['actual_baseline_unit_memory_peak_bytes']+6*FULL_CPU_BYTES<=PEAK_BYTES
        and type(envelope['actual_candidate_unit_memory_peak_bytes']) is int
        and 0<envelope['actual_candidate_unit_memory_peak_bytes']<=PEAK_BYTES
        and baseline_memory['max_bytes']==candidate_memory['max_bytes']==PEAK_BYTES+RESERVE_BYTES,
        'Only actually measured8767/2032 geometry within160GiB and192GiB cgroup is qualified')
    state = row['qualified_current_policy']
    legacy_gate.proof.require(set(state) == {'version','checkpoint'} and row['base_checkpoint_sha256']==adapter.BASE_SHA,
        'Exact qualified policy tuple and separate base checkpoint hash required')
    if state['version'] == 'base':
        legacy_gate.proof.require(state['checkpoint'] == BASE_POLICY_CHECKPOINT, 'Original actual BASE policy identifier required')
    else:capacity=verify_nonzero_capacity(row,state)
    return {**envelope, 'admitted_fresh_load_highwater_bytes': envelope['actual_baseline_unit_memory_peak_bytes'] if state['version']=='base' else capacity['actual_pre_cache_unit_memory_peak_bytes']}


def actual_memory_gate(args, selected, before_cache):
    from qat_native_marlin_short_CPU_cache_scope_v1 import owned_memory_identity
    artifact = args.output.parent
    manifest = load(artifact / 'manifest.json'); owner = load(artifact / 'parent_owned_v1.json')
    admission = load(artifact / 'parent_admission_v1.json')
    legacy_gate.proof.require(manifest['native_storage_selection']==selected
        and manifest['runtime_contract']['native_storage_selection']==selected,
        'Actual owner manifest must bind this exact selected storage/attention mode')
    groups = [line.partition('0::')[2] for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::')]
    proc = Path('/proc') / str(owner['main_pid'])
    main_groups = [line.partition('0::')[2] for line in (proc / 'cgroup').read_text().splitlines() if line.startswith('0::')]
    legacy_gate.proof.require(len(groups) == len(main_groups) == 1, 'Actual original unified owner cgroup required')
    owned_memory_identity({'unit': manifest['unit'], 'artifact_root': str(artifact)}, manifest, admission, owner,
        groups[0], os.environ.get('INVOCATION_ID'), sha(artifact / 'manifest.json'),
        int((proc / 'stat').read_text().rsplit(')', 1)[1].split()[19]), main_groups[0])
    directory = Path('/sys/fs/cgroup') / groups[0].lstrip('/')
    peak, maximum = int((directory / 'memory.peak').read_text()), int((directory / 'memory.max').read_text())
    available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    valid = maximum == PEAK_BYTES + RESERVE_BYTES and peak <= PEAK_BYTES
    if before_cache:
        envelope = qualification_gate(selected['actual_cache_qualification'])
        valid = valid and peak <= envelope['admitted_fresh_load_highwater_bytes'] and available >= 6 * FULL_CPU_BYTES + RESERVE_BYTES
    import torch
    import torch.distributed as dist
    if dist.is_initialized():
        guard = torch.tensor(int(valid), dtype=torch.int32, device=torch.device('cuda', int(os.environ['LOCAL_RANK'])))
        dist.all_reduce(guard, op=dist.ReduceOp.MIN); valid = bool(guard.item())
    legacy_gate.proof.require(valid, 'Actual owned unit160GiB planning peak/cache reserve exceeded')
    return {'actual_unit': owner['unit'], 'actual_invocation_id': owner['invocation_id'],
        'actual_cgroup': str(directory), 'actual_memory_peak_bytes': peak, 'actual_memory_max_bytes': maximum,
        'host_MemAvailable_bytes': available, 'peak_budget_bytes': PEAK_BYTES,
        'load_highwater_compared_to_earned_completed_diagnostic_baseline': before_cache,
        'fresh_load_highwater_relabelled_as_completed_baseline': False}


def legacy_learner(kind):
    import resum_grpo_training_native_value_v4 as v4
    import resum_grpo_training_native_value_v5 as v5
    import resum_grpo_training_native_value_v6 as v6
    learners = {item._BASE_CONTRACT['kind']: item for item in (v4, v5, v6)}
    legacy_gate.proof.require(kind in learners, 'Only exact original V4/V5/V6 legacy checkpoints supported')
    result = learners[kind]; result.configure_policy_factory('qat_bf16_recomputed_policy_v25')
    result._RESUME_COMPATIBILITY = None
    return result


def legacy_resume(directory, version, checkpoint, base_sha, prepared_sha):
    previous = legacy_learner(load(directory / 'training_state.json')['contract']['kind'])
    return previous._same_contract_resume(directory, version, checkpoint, base_sha, prepared_sha) if previous.CONTRACT['kind'].endswith(('v5', 'v6')) else previous.verify_resume(directory, version, checkpoint, base_sha, prepared_sha)


def make_compatibility(directory, original_V6_compatibility=None):
    import resum_grpo_training_native_value_v6_short_CPU_cache_v1 as successor
    directory = Path(directory).resolve(strict=True); state = load(directory / 'training_state.json')
    legacy_gate.proof.require(directory.is_relative_to(LAB / 'experiments'), 'Exact immutable published legacy export required')
    legacy_resume(directory, state['policy_version'], state['adapter_sha256'], state['base_sha256'], '0' * 64)
    previous = legacy_learner('resum_grpo_training_native_value_v6')
    successor.configure_policy_factory('qat_bf16_recomputed_policy_v25')
    legacy_gate.proof.require(successor.CONTRACT == {**previous.CONTRACT, **CONTRACT_DELTA}, 'Only explicit storage/source profile delta is compatible')
    if state['contract']['kind'] != previous.CONTRACT['kind']:
        from native_value_PP1_multi_resume_compatibility_v1 import verify_compatibility as verify_original
        legacy_gate.proof.require(original_V6_compatibility is not None, 'Retain explicit original PP3/single-owner to V6 compatibility')
        verify_original(original_V6_compatibility['path'], directory, previous.CONTRACT, previous.SOURCE_RECORD)
        checked(original_V6_compatibility)
    else: legacy_gate.proof.require(original_V6_compatibility is None, 'Original V6 needs no geometry upgrade receipt')
    return {'kind': COMPATIBILITY_KIND, 'checkpoint': str(directory), 'training_state_sha256': sha(directory / 'training_state.json'),
        'original_source_sha256': state['source_sha256'], 'original_contract': state['contract'],
        'successor_source_packet': {'path': str(PACKET), 'sha256': sha(PACKET)}, 'successor_contract': successor.CONTRACT,
        'original_V6_compatibility': original_V6_compatibility, 'adapter_sha256': state['adapter_sha256'],
        'rank_state_sha256': state['rank_state_sha256'], 'updates_completed': state['updates_completed'],
        'applied_prepared_sha256': state['applied_prepared_sha256'], 'checkpoint_files_changed': False, 'optimizer_admission': False}


def verify_compatibility(receipt, directory, contract):
    path = Path(receipt).resolve(strict=True); actual = load(path)
    legacy_gate.proof.require(path.is_relative_to(LAB / 'experiments') and actual == make_compatibility(directory, actual.get('original_V6_compatibility'))
        and actual['successor_contract'] == contract, 'Exact immutable legacy full6 profile compatibility required')
    return actual


def verify_profile_completion(directory, metadata):
    selection = metadata['runtime_contract']['native_storage_selection']
    if selection['whole_CPU_cache_enabled']: qualification_gate(selection['actual_cache_qualification'])
    for rank in range(6):
        receipt = load(directory.parent / ('short_CPU_cache_profile_rank%d_completion_v1.json' % rank))
        update=load(directory/('update-rank%d.json'%rank))
        legacy_gate.proof.require(receipt['kind'] == 'V6_short_CPU_cache_profile_rank_completion_v1'
            and receipt['status'] == 'pass' and receipt['rank'] == rank and receipt['current_boot_id'] == current_boot()
            and receipt['source_sha256'] == source_pins() and receipt['runtime_contract'] == metadata['runtime_contract']
            and receipt['training_state_sha256'] == sha(directory / 'training_state.json')
            and receipt['invocation_id']==update['invocation_id']
            and update['source_sha256']==source_pins() and update['runtime_contract']==metadata['runtime_contract']
            and update['rank']==rank and update['optimizer_steps']==1 and update['adapter_sha256']==metadata['adapter_sha256']
            and receipt['selection'] == selection and receipt['cache_released_before_sole_step'] is True
            and receipt['actual_memory']['actual_memory_peak_bytes'] <= PEAK_BYTES
            and receipt['actual_memory']['actual_memory_max_bytes'] == PEAK_BYTES + RESERVE_BYTES,
            'All6 actual whole-unit memory and release receipts required for this profile export')


def fresh_resume_gate(directory):
    state = load(directory / 'training_state.json')
    path = directory.parent / 'root_short_CPU_cache_actual_fresh_resume_v1.json'
    row = load(path)
    legacy_gate.proof.require(row['kind'] == 'ROOT_V6_short_CPU_cache_actual_fresh_resume_v1'
        and row['status'] == 'pass' and row['current_boot_id'] == current_boot()
        and row['production_source_packet'] == {'path':str(PACKET),'sha256':sha(PACKET)}
        and row['export_checkpoint'] == {'path':str(directory),'training_state_sha256':sha(directory / 'training_state.json'),
            'adapter_tensor_sha256':state['adapter_sha256'],'policy_version':state['policy_version'],
            'updates_completed':state['updates_completed']}, 'Actual current-boot exact profile export fresh-resume receipt required')
    manifest, owner = checked(row['restore_manifest']), checked(row['restore_parent_owned'])
    legacy_gate.proof.require(manifest['update_dir'] == str(directory)
        and manifest['kind'] == 'resum_native_K6_restore_parent_v4' and manifest['unit'] == owner['unit']
        and manifest['native_storage_profile'] == PROFILE
        and set(row['all6_restore_results']) == set(map(str,range(6))), 'Actual new-profile restore owner and all6 results required')
    for rank, link in row['all6_restore_results'].items():
        result = checked(link)
        legacy_gate.proof.require(result['rank'] == int(rank) and result['status'] == 'restore_only_full_genuine_segment_complete'
            and result['manifest_sha256'] == row['restore_manifest']['sha256']
            and result['source_sha256'] == manifest['source_sha256'] and result['invocation_id'] == owner['invocation_id']
            and result['optimizer_steps'] == 0 and result['optimizer_admission'] is False
            and result['updates_completed_unchanged'] == state['updates_completed']
            and result['consumed_prepared_sha256'] == state['applied_prepared_sha256'][-1]
            and result['adapter_sha256'] == state['adapter_sha256'] and result['CPU_CUDA_RNG_exact'] is True
            and result['exported_vs_restored_scores_exact'] is True and result['frozen_base_sentinels_unchanged'] is True
            and set(result['optimizer_state']['optimizer_step_values']) == {float(state['updates_completed'])},
            'All6 genuine adapter/AdamW/CPU-CUDA RNG/score restore must pass before serving')
    for relative, digest in row['source_and_raw_proofs'].items():
        legacy_gate.proof.require(sha(ROOT / relative) == digest, 'Actual profile fresh-resume proof changed')
    return {'path':str(path),'sha256':sha(path)}


def verify_actual_export(config):
    directory = Path(config['adapter_directory']); state = load(directory / 'training_state.json')
    if state.get('contract', {}).get('native_storage_profile') != PROFILE: return legacy_export.verify_actual_export(config)
    import resum_grpo_training_native_value_v6_short_CPU_cache_v1 as learner
    learner.configure_policy_factory('qat_bf16_recomputed_policy_v25')
    legacy_gate.proof.require(state['contract'] == learner.CONTRACT and state['source_sha256'] == source_pins(), 'Exact actual cache profile export source/contract required')
    learner._RESUME_COMPATIBILITY = None
    learner.verify_resume(directory, state['policy_version'], state['adapter_sha256'], state['base_sha256'], '0' * 64)
    fresh_resume_gate(directory)
    return adapter.export_identity({'current_head_capture': config})

configure_actual_export = FunctionType(legacy_export.configure_actual_export.__code__, globals(),
    legacy_export.configure_actual_export.__name__, legacy_export.configure_actual_export.__defaults__)
