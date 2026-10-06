"""Isolated captured-input cycle admission, state identities and original ownership."""
import argparse
import ast
import copy
from contextlib import contextmanager
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback
from types import FunctionType

import qat_native_marlin_BASE_full_worker_v1 as frozen
import BASE_cache_matched_cycle_comparison_v1 as benchmark

ROOT, LAB, controls, learner, require = frozen.ROOT, frozen.LAB, frozen.controls, frozen.learner, frozen.require
atomic_new_json = __import__('learner_suffix_discriminator_v2').atomic_new_json
state_summary, save_gradients, compare_gradients = frozen.state_summary, frozen.save_gradients, frozen.compare_gradients
ARMS = ('baseline', 'whole_cpu_cache_short_local_head8')
KIND = 'BASE_cache_matched_cycle_parent_v1'
STATE_KIND = 'BASE_cache_matched_cycle_diagnostic_state_v1'
PROFILE = {'kind': 'isolated_BASE_whole_CPU_cache_short_local_head8_comparison_v1',
    'objective_LoRA_initializer_step_export_restore': 'unchanged_effective_V4_factory25_seed7',
    'attention_kernel': 'COMMON_forced_EFFICIENT_ATTENTION',
    'baseline_attention_backend': 'gemma_tiled_efficient_training_v8',
    'candidate_attention_backend': 'gemma_short_local_head8_attention_v1',
    'candidate_attention_scope': 'local_GQA2_head8_backward_only_at_max_query_key_context_le16384',
    'candidate_attention_fallback': 'original_V8_for_global_nonGQA2_or_context_gt16384',
    'step_export_reload_fresh_restore_attention': 'original_V8',
    'candidate_full144_attention_gradient_qualification': 'earned_by_actual_comparison_before_candidate_step_only',
    'deterministic_algorithms': True, 'deterministic_warn_only': False,
    'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'learning_rate': 1e-5,
    'candidate_storage_scope': 'whole_prepared_CPU_cache_during_native_audit_and_backward_only',
    'candidate_CPU_limit_bytes': 16535715840, 'baseline_CPU_limit_bytes': 306561024,
    'step_export_reload_fresh_restore_storage': 'original_V4_one_current_layer',
    'cache_release_before_clip_and_step': True, 'full32k_cache_or_COMMON_mode_qualified': False,
    'production_admission': False}
FULL_PACKET = LAB / 'reports/launch_qat_native_marlin_BASE_full_parent_v1_CPU_candidate.json'
FULL_SHA = '63a0a49e3f024a788e9601568d5e7f8843c5a99105c5d094d7e3a030e20857d4'
FULL_REVIEW = LAB / 'reports/qat_native_marlin_BASE_full_parent_v1_independent_source_review.json'
FULL_REVIEW_SHA = '356f0338fc014d025d30b2d2e2768ee3240a5f89bba881c845af64b4e0a1a5e6'
HEAD8_PACKET = LAB / 'reports/short_local_head8_six_call_v1_CPU_candidate.json'
HEAD8_SHA = '3789739dfca271748dcf50e05f94dc5b454f0915ce32e16e16eb1a878ff7a667'
HEAD8_REVIEW = LAB / 'reports/short_local_head8_six_call_v1_independent_source_review.json'
HEAD8_REVIEW_SHA = '90cbcb4ceeb22b46bfac42bee618a319b4cbca8c5b60bb941a4683220233005d'
_ORIGINAL_CACHE_BINDINGS = (benchmark.storage.native._current_layer, benchmark.storage.native._native_prepared,
    benchmark.storage.native._CPU_CACHE, benchmark.storage.native._GPU_CACHE, benchmark.storage.native._METRICS)


def checked(path, digest):
    path = Path(path).resolve()
    require(path.is_relative_to(ROOT) and path.is_file() and not path.is_symlink()
        and controls.digest(path) == digest, 'Exact immutable diagnostic file required: ' + str(path))
    return controls.read_json(path)


def preflight(path):
    path = Path(path).resolve(); manifest = controls.read_json(path)
    require(path == LAB / 'experiments' / manifest['id'] / 'manifest.json'
        and re.fullmatch(r'RESUMBASECYCLE[A-Z0-9]{1,32}', manifest['id'])
        and manifest['kind'] == KIND and manifest['unit'] == 'grpo-lab-' + manifest['id'].lower() + '.service'
        and manifest['root_restore_evaluation_authorized'] is True,
        'Separate create-only ROOT matched-cycle namespace required')
    require(manifest['diagnostic_runtime_profile'] == PROFILE
        and manifest['comparison_branches'] == list(ARMS)
        and manifest['diagnostic_optimizer_steps_per_arm'] == 1
        and manifest['optimizer_admission'] is False and manifest['production_admission'] is False
        and manifest['input_consumption'] is False and manifest['candidate_checkpoint_consumption'] is False
        and manifest['real_training_registry_mutation'] is False
        and manifest['real_campaign_iteration_counter_mutation'] is False
        and manifest['comparison_tolerance'] is None and manifest['selected_original_calls'] == 144
        and manifest['partial_workload'] is False, 'Exact diagnostic stepping/export scope required')
    pins = manifest['source_sha256']
    for relative in pins: controls.pinned(ROOT / relative, pins)
    for name in ('BASE_cache_matched_cycle_common_v1.py', 'BASE_cache_matched_cycle_comparison_v1.py',
        'BASE_cache_matched_cycle_update_worker_v1.py', 'BASE_cache_matched_cycle_restore_worker_v1.py'):
        controls.pinned(LAB / 'adapters' / name, pins)
    packet = checked(FULL_PACKET, FULL_SHA); review = checked(FULL_REVIEW, FULL_REVIEW_SHA)
    require(review['status'] == 'pass_CPU_source_scope_only' and packet['CPU_checks_status'] == 'pass'
        and all(pins.get(relative) == digest for relative, digest in packet['source_sha256'].items()),
        'All254 immutable source prerequisites must be preserved')
    head8 = checked(HEAD8_PACKET, HEAD8_SHA); peer = checked(HEAD8_REVIEW, HEAD8_REVIEW_SHA)
    require(peer['kind'] == 'short_local_head8_six_call_v1_independent_source_review'
        and peer['status'] == 'pass' and peer['independent_review'] is True and peer['blocking_source_findings'] == []
        and peer['reviewed_packet'] == {'path': str(HEAD8_PACKET), 'sha256': HEAD8_SHA}
        and peer['source_sha256'] == head8['source_sha256'] and peer['actual_fullmodel_head8_gradient_qualification'] is False
        and all(pins.get(relative) == digest for relative, digest in head8['source_sha256'].items()),
        'Reviewed head8 source only; full144 model equality must still be earned before candidate step')
    gate = frozen.control_gate.verify(manifest['resolved_control_verdict'])
    require(gate['branch_backend'] == {'control_deterministic_algorithms': True,
        'control_deterministic_warn_only': False, 'attention_backend': 'unchanged_forced_EFFICIENT_ATTENTION'}
        and manifest['branch_backend'] == gate['branch_backend'], 'Actual resolved COMMON strict control required')
    require(all(pins.get(relative) == digest for relative, digest in gate['source_and_evidence_sha256'].items()),
        'Actual control raw evidence must be pinned')
    frozen.cycle_gate.first_cycle_gate(manifest['first_cycle_receipt'])
    frozen.native.checkpoint_gate(manifest['current_model_identity'])
    request = manifest['resource_request']
    require(request['host_ram_peak_gib_estimate'] == 160 and request['host_ram_reserve_gib'] == 32
        and request['timeout_seconds'] == 14400 and request['ports'] == [29804, 29805]
        and request['disk_output_quota_gib'] == 5, 'Exact matched-cycle resource bounds required')
    group = LAB / 'experiments/FRESHHEADK6FASTAPI5BOOT3'
    paths = [controls.pinned(manifest[name], pins) for name in
        ('benchmark_prepared_rollouts', 'benchmark_provenance', 'benchmark_native_current_values')]
    require(paths == [group / 'prepared_rollouts.json', group / 'preparation_proof.json',
        group / 'native_current_head_values_v1/native_current_values.json'], 'Exact saved full BASE group1 required')
    inputs = benchmark.prepare(*paths)
    bounds = benchmark.storage.workload_bounds(inputs)
    require(inputs['plan']['original_calls'] == 144 and bounds['maximum_combined_tokens'] == 8767
        and bounds['maximum_action_tokens'] == 2032 and bounds['whole_CPU_cache_shape_eligible'],
        'Only the actual captured full144 short envelope is qualified')
    inputs.update(control_deterministic_algorithms=True,
        cache_resource_bounds={'peak_budget_bytes': 160 * 2**30, 'host_reserve_bytes': 32 * 2**30},
        cache_owner_expectation={'unit': manifest['unit'], 'artifact_root': request['artifact_root']})
    return manifest, {'runtime_contract': {'learning_rate': 1e-5}}, inputs


# Retain all original process/cgroup/invocation/resources/shared-lease checks.
# Here the actual MainPID is the sequential coordinator, not its torchrun child.
import qat_bf16_context32k_backward_v5 as ownership
_owner_tree = ast.parse(inspect.getsource(ownership.original_owner_gate))
_owner_tree.body[0].name = 'coordinator_owner_gate'
_owner_changes = []
for node in ast.walk(_owner_tree):
    if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'entry':
        node.value = ast.parse("command.index('/usr/bin/python3')", mode='eval').body; _owner_changes.append('entry')
    elif isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'allowed':
        node.value = ast.parse('[command[entry:]]', mode='eval').body; _owner_changes.append('allowed')
if _owner_changes != ['entry', 'allowed']: raise ValueError('Pinned coordinator owner command structure changed')
exec(compile(ast.fix_missing_locations(_owner_tree), __file__, 'exec'),
    _owner_globals := {**ownership.__dict__}, _owner_functions := {})
_coordinator_owner = _owner_functions['coordinator_owner_gate']


def coordinator_owner_gate(manifest, owner):
    command = manifest['command']; entry = command.index('/usr/bin/python3')
    require(command[entry:] == manifest['coordinator_command'], 'Exact reviewed coordinator MainPID argv required')
    spec = manifest['diagnostic_source_review']
    require(isinstance(spec, dict) and bool(manifest['diagnostic_source_packet_sha256']),
        'Actual runtime must have the focused independent diagnostic source review')
    review = checked(controls.pinned(spec['path'], manifest['source_sha256']), spec['sha256'])
    packet_path = LAB / 'reports/launch_BASE_cache_matched_cycle_parent_v1_CPU_candidate.json'
    packet = checked(controls.pinned(packet_path, manifest['source_sha256']), manifest['diagnostic_source_packet_sha256'])
    require(review['kind'] == 'BASE_cache_matched_cycle_v1_independent_source_review'
        and review['status'] == 'pass_CPU_source_scope_only' and review['independent_review'] is True
        and review['blocking_source_findings'] == []
        and review['reviewed_packet'] == {'path': str(packet_path), 'sha256': manifest['diagnostic_source_packet_sha256']}
        and packet['kind'] == 'BASE_cache_matched_cycle_v1_CPU_candidate'
        and packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False
        and all(manifest['source_sha256'].get(relative) == digest for relative, digest in packet['source_sha256'].items()),
        'Exact reviewed cycle source packet must bind actual diagnostic runtime')
    return FunctionType(_coordinator_owner.__code__, {**_owner_globals,
        'UNIT': manifest['unit'], 'RUN_ID': manifest['id']})(manifest, owner)


_header = copy.deepcopy(frozen.restore._restore_tree.body[0])
_end = next(index for index, node in enumerate(_header.body)
    if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'evidence')
_header.name = 'owned_start'; _header.body = _header.body[:_end]
_header.body.append(ast.parse('return manifest, metadata, segment, output, rank, identity').body[0])
_header_replacements = 0
for index, node in enumerate(_header.body):
    if isinstance(node, ast.Expr) and ast.unparse(node).startswith('FunctionType(ownership.original_owner_gate.__code__'):
        _header.body[index] = ast.parse('coordinator_owner_gate(manifest, owner)').body[0]; _header_replacements += 1
if _header_replacements != 1: raise ValueError('Pinned owned_start owner call changed')
exec(compile(ast.fix_missing_locations(ast.Module(body=[_header], type_ignores=[])), __file__, 'exec'),
    _header_globals := {**frozen.owned_start.__globals__, 'preflight': preflight,
        'coordinator_owner_gate': coordinator_owner_gate}, _header_functions := {})
owned_start = _header_functions['owned_start']


@contextmanager
def common_backend():
    import torch
    require(not torch.cuda.is_initialized() and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8',
        'COMMON strict workspace and setting must precede CUDA initialization')
    prior = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=False)
    try: yield
    finally: torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])


def evidence(path, manifest, rank, identity, arm, phase):
    require(arm in ARMS and phase in ('update', 'restore'), 'Exact diagnostic arm and phase required')
    return {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'worker_cgroup': Path('/proc/self/cgroup').read_text().strip(),
        'manifest_sha256': controls.digest(path), 'source_sha256': manifest['source_sha256'],
        'diagnostic_runtime_profile': PROFILE, 'arm': arm, 'phase': phase,
        'input_consumption': False, 'candidate_checkpoint_consumption': False, 'production_admission': False}


def phase_record(path, manifest, arm, phase, rank):
    artifact = Path(manifest['resource_request']['artifact_root'])
    phase_receipt = controls.read_json(artifact / arm / (phase + '_closed.json'))
    require(phase_receipt['manifest_sha256'] == controls.digest(path)
        and phase_receipt['invocation_id'] == os.environ['INVOCATION_ID']
        and phase_receipt['arm'] == arm and phase_receipt['phase'] == phase
        and phase_receipt['all6_passed'] is True and phase_receipt['torchrun_exit_code'] == 0,
        'Actual preceding six-rank phase closure required')
    link = phase_receipt['rank_results'][str(rank)]
    row = checked(link['path'], link['sha256'])
    require(Path(link['path']) == artifact / arm / phase / f'rank_{rank}_result.json'
        and row['rank'] == rank and row['arm'] == arm and row['phase'] == phase
        and row['manifest_sha256'] == phase_receipt['manifest_sha256']
        and row['invocation_id'] == phase_receipt['invocation_id']
        and row['source_sha256'] == manifest['source_sha256']
        and row['diagnostic_runtime_profile'] == PROFILE, 'Exact earlier phase/rank/source identity required')
    return row


def rng_summary(device):
    import torch
    return state_summary({'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(device)})


def require_cache_closed(policy=None):
    native = benchmark.storage.native
    require(not benchmark.storage._ACTIVE_SCOPE and native.CPU_LIMIT_BYTES == PROFILE['baseline_CPU_limit_bytes']
        and all(actual is expected for actual, expected in zip((native._current_layer, native._native_prepared,
            native._CPU_CACHE, native._GPU_CACHE, native._METRICS), _ORIGINAL_CACHE_BINDINGS, strict=True))
        and not native._CPU_CACHE and not native._GPU_CACHE,
        'Whole CPU retention must be released before original clip/step/export')
    if policy is not None:
        configs = [policy.config, *[layer.self_attn.config for layer in policy.text_model.layers]]
        require(len(policy.text_model.layers) == 60 and all(config._attn_implementation == benchmark.head8.attention.baseline.NAME for config in configs),
            'Every original V8 attention config must be restored before original clip/step/export')
    return {'whole_CPU_cache_scope_closed': True, 'attention_config_restored_to_original_V8_before_step': policy is not None,
        'CPU_limit_bytes': native.CPU_LIMIT_BYTES,
        'CPU_cache_entries': len(native._CPU_CACHE), 'GPU_cache_entries': len(native._GPU_CACHE)}


def diagnostic_metadata(manifest, arm, checksum, initial, gathered):
    return {'schema_version': 1, 'kind': STATE_KIND, 'arm': arm,
        'base_sha256': controls.CHECKPOINT_SHA, 'adapter_sha256': checksum,
        'diagnostic_optimizer_updates': 1,
        'diagnostic_captured_prepared_sha256': controls.digest(manifest['benchmark_prepared_rollouts']),
        'rank_state_sha256': dict(zip(map(str, range(6)), gathered)),
        'runtime_contract': {'kind': STATE_KIND, 'learning_rate': 1e-5},
        'unchanged_math_source_contract': learner.CONTRACT,
        'diagnostic_runtime_profile': PROFILE, 'source_sha256': manifest['source_sha256'],
        'initial_adapter_sha256': initial, 'initialization_label': 'fresh_seed7_reconstruction',
        'historical_training_before_adapter_checksum': 'UNOBSERVED',
        'manifest_sha256': controls.digest(Path(manifest['resource_request']['artifact_root']) / 'manifest.json'),
        'invocation_id': os.environ['INVOCATION_ID'], 'input_consumption': False,
        'candidate_checkpoint_consumption': False, 'production_admission': False,
        'status': 'diagnostic_update_export_reload_complete_fresh6_restore_still_required'}


def validate_diagnostic_export(path, manifest, arm):
    artifact = Path(manifest['resource_request']['artifact_root'])
    update = artifact / arm / 'updated'
    require(update.is_dir() and not update.with_name('updated.partial').exists(), 'Actual published diagnostic export required')
    metadata = controls.read_json(update / 'diagnostic_state.json')
    require(metadata['kind'] == STATE_KIND and metadata['arm'] == arm
        and metadata['diagnostic_optimizer_updates'] == 1 and metadata['base_sha256'] == controls.CHECKPOINT_SHA
        and metadata['source_sha256'] == manifest['source_sha256'] and metadata['diagnostic_runtime_profile'] == PROFILE
        and metadata['manifest_sha256'] == controls.digest(path) and metadata['invocation_id'] == os.environ['INVOCATION_ID']
        and metadata['diagnostic_captured_prepared_sha256'] == controls.digest(manifest['benchmark_prepared_rollouts'])
        and metadata['input_consumption'] is False and metadata['candidate_checkpoint_consumption'] is False
        and metadata['production_admission'] is False
        and not {'updates_completed', 'applied_prepared_sha256', 'policy_version', 'contract'}.intersection(metadata),
        'Diagnostic exports must have explicit actual source/storage scope and no production chain fields')
    require(set(metadata['rank_state_sha256']) == {str(rank) for rank in range(6)}, 'All6 saved diagnostic states required')
    for rank in range(6):
        row = phase_record(path, manifest, arm, 'update', rank)
        require(row['optimizer_steps'] == 1 and row['adapter_sha256'] == metadata['adapter_sha256']
            and row['cache_closed_before_step']['whole_CPU_cache_scope_closed'] is True,
            'Actual all6 original sole-step and cache release required')
        for name, digest in metadata['rank_state_sha256'][str(rank)].items():
            require(name in ('optimizer', 'rng') and controls.digest(update / f'{name}-rank{rank}.pt') == digest,
                'Actual saved all6 AdamW/RNG payload changed')
    learner.old.resum.verify_adapter_manifest(update, metadata['adapter_sha256'])
    config = controls.read_json(update / 'adapter_config.json')
    require(config['r'] == 32 and config['lora_alpha'] == 64 and config['lora_dropout'] == 0
        and config['target_modules'] == ['q_proj', 'v_proj']
        and Path(config['base_model_name_or_path']).resolve() == learner.BASE.resolve()
        and controls.read_json(update / 'adapter_manifest.json')['adapter_dtype'] == 'bfloat16',
        'Original BF16 rank32 qv export configuration required')
    return update, metadata
