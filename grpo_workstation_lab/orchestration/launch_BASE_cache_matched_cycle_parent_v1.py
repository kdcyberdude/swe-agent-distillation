"""ROOT captured-input matched training cycles; no campaign consumption or serving claim."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

R = Path(__file__).resolve().parents[2]; G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import launch_qat_native_marlin_BASE_full_parent_v1 as frozen
import plan_BASE_cache_matched_cycle_v1 as plan

c, p = frozen.c, frozen.p
ARMS = ('baseline', 'whole_cpu_cache_short_local_head8')
KIND = 'BASE_cache_matched_cycle_parent_v1'
RECEIPT_KIND = 'BASE_cache_matched_captured_input_cycle_v1'
COMMON = G / 'adapters/BASE_cache_matched_cycle_common_v1.py'
UPDATE = G / 'adapters/BASE_cache_matched_cycle_update_worker_v1.py'
RESTORE = G / 'adapters/BASE_cache_matched_cycle_restore_worker_v1.py'
PACKET = G / 'reports/launch_BASE_cache_matched_cycle_parent_v1_CPU_candidate.json'
AUDIT = G / 'reports/BASE_cache_matched_cycle_v1_source_audit.json'
GROUP = G / 'experiments/FRESHHEADK6FASTAPI5BOOT3'
PROFILE = ast.literal_eval(next(node.value for node in ast.parse(COMMON.read_text()).body
    if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'PROFILE' for target in node.targets)))


def link(path): return {'path': str(path), 'sha256': p.sha(path)}


def source_pins():
    pins = dict(c.checked(plan.FULL_PACKET, plan.FULL_SHA)['source_sha256'])
    c.checked(plan.FULL_REVIEW, plan.FULL_REVIEW_SHA)
    head8_packet = G / 'reports/short_local_head8_six_call_v1_CPU_candidate.json'
    head8_review = G / 'reports/short_local_head8_six_call_v1_independent_source_review.json'
    reviewed = c.checked(head8_packet, '3789739dfca271748dcf50e05f94dc5b454f0915ce32e16e16eb1a878ff7a667')
    c.checked(head8_review, '90cbcb4ceeb22b46bfac42bee618a319b4cbca8c5b60bb941a4683220233005d')
    c.require(all(relative not in pins or pins[relative] == digest for relative, digest in reviewed['source_sha256'].items()),
        'Reviewed full/head8 common source pins must agree')
    pins.update(reviewed['source_sha256'])
    pending = [Path(__file__), COMMON, UPDATE, RESTORE, G / 'tests/test_BASE_cache_matched_cycle_v1.py']
    directories = [G / name for name in ('adapters', 'orchestration', 'tests')] + [R / 'benchmarks']
    seen = set()
    while pending:
        path = pending.pop().resolve()
        if path in seen: continue
        seen.add(path); pins[str(path.relative_to(R))] = p.sha(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                for directory in directories:
                    dependency = directory / (name.split('.')[0] + '.py')
                    if dependency.is_file(): pending.append(dependency); break
    for path in (plan.FULL_PACKET, plan.FULL_REVIEW, head8_packet, head8_review, AUDIT, GROUP / 'result.json'):
        pins[str(path.relative_to(R))] = p.sha(path)
    return dict(sorted(pins.items()))


def validate_manifest_without_writing(manifest):
    code = """import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import BASE_cache_matched_cycle_common_v1 as worker
manifest=json.load(sys.stdin);expected=Path(sys.argv[2]);original=worker.controls.read_json
worker.controls.read_json=lambda path:manifest if Path(path).resolve()==expected else original(path)
_,_,inputs=worker.preflight(expected)
import torch
assert not torch.cuda.is_initialized()
print(json.dumps({'status':'matched_cycle_original144_CPU_preflight_pass','CUDA_initialized':False,
 'original_group_calls':inputs['plan']['original_calls'],'launch_admitted':False,
 'input_consumption':False,'production_admission':False,'diagnostic_optimizer_steps_per_arm_if_executed':1}))
"""
    result = subprocess.run([str(R / 'benchmarks/.venv/bin/python'), '-c', code,
        str(G / 'adapters'), str(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')],
        input=json.dumps(manifest), capture_output=True, text=True, timeout=1800,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
            'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'})
    c.require(result.returncode == 0, 'Actual isolated cycle CPU preflight failed: ' + result.stderr)
    return json.loads(result.stdout)


def review_gate(spec, packet_sha):
    review = c.checked(spec['path'], spec['sha256'])
    c.require(review['kind'] == 'BASE_cache_matched_cycle_v1_independent_source_review'
        and review['status'] == 'pass_CPU_source_scope_only' and review['independent_review'] is True
        and review['reviewed_packet'] == {'path': str(PACKET), 'sha256': packet_sha}
        and review['blocking_source_findings'] == [], 'Exact focused independent cycle source review required')
    return review


def build(args):
    c.require(re.fullmatch(r'RESUMBASECYCLE[A-Z0-9]{1,32}', args.id), 'Separate fresh matched-cycle namespace required')
    artifact = G / 'experiments' / args.id
    c.require(not artifact.exists(), 'Create-only cycle namespace already exists')
    pins = source_pins(); c.verify_pins(pins)
    if args.resolved_control_verdict is None or args.first_cycle_receipt is None:
        c.require(not args.execute, 'Earned current-boot strict control and actual first cycle required')
        return None, {'status': 'CPU_cycle_dry_pending_actual_control_links', 'launch_admitted': False}
    gate = frozen.control_gate.verify({'path': str(args.resolved_control_verdict.resolve()),
        'sha256': args.resolved_control_verdict_sha})
    c.require(gate['branch_backend']['control_deterministic_algorithms'] is True,
        'Only actual COMMON strict control admits this matched comparison')
    cycle = {'path': str(args.first_cycle_receipt.resolve()), 'sha256': args.first_cycle_receipt_sha}
    frozen.cycle_gate.first_cycle_gate(cycle); model = frozen.cycle_gate.current_model()
    pins.update(gate['source_and_evidence_sha256'])
    paths = [GROUP / 'prepared_rollouts.json', GROUP / 'preparation_proof.json',
        GROUP / 'native_current_head_values_v1/native_current_values.json', GROUP / 'manifest.json',
        GROUP / 'complete_group_binding_v1.json', Path(cycle['path']), Path(model['path'])]
    for path in paths: pins[str(path.relative_to(R))] = p.sha(path)
    review = None
    if args.execute:
        packet = c.checked(PACKET, args.parent_packet_sha or '')
        c.require(packet['kind'] == 'BASE_cache_matched_cycle_v1_CPU_candidate'
            and packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False,
            'Exact cycle source CPU packet required')
        c.verify_pins(packet['source_sha256'])
        c.require(args.source_review is not None and args.source_review_sha,
            'Focused independent new cycle review required before runtime')
        review = {'path': str(args.source_review.resolve()), 'sha256': args.source_review_sha}
        review_gate(review, args.parent_packet_sha)
        for path in (PACKET, Path(review['path'])): pins[str(path.relative_to(R))] = p.sha(path)
    coordinator = ['/usr/bin/python3', str(Path(__file__).resolve()), '--coordinator', '--manifest', str(artifact / 'manifest.json')]
    request = {'artifact_root': str(artifact), 'physical_gpu_indices': list(range(6)),
        'gpu_uuids': [row['uuid'] for row in c.load(G / 'inventory/hardware.json')['gpus'][:6]],
        'cpu_threads': 24, 'host_ram_peak_gib_estimate': 160, 'host_ram_reserve_gib': 32,
        'docker_slots': 0, 'ports': [29804, 29805], 'timeout_seconds': 14400, 'timeout_stop_seconds': 90,
        'disk_free_min_gib': 100, 'disk_output_quota_gib': 5,
        'per_gpu_peak_vram_gib_estimate_by_index': [27, 27, 23, 23, 23, 27], 'per_gpu_reserve_gib': .4}
    manifest = {'schema_version': 1, 'kind': KIND, 'id': args.id, 'unit': 'grpo-lab-' + args.id.lower() + '.service',
        'resource_request': request, 'coordinator_command': coordinator,
        'command': ['/usr/bin/env', '--chdir=' + str(R), 'CUDA_DEVICE_ORDER=PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5',
            'PYTHONPATH=' + str(R / 'benchmarks/.venv/lib/python3.12/site-packages'),
            'QAT_LAB_GPU_LEASE=1', 'CUBLAS_WORKSPACE_CONFIG=:4096:8', 'PYTHONDONTWRITEBYTECODE=1',
            'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', 'OMP_NUM_THREADS=4', 'MKL_NUM_THREADS=4', *coordinator],
        'source_sha256': dict(sorted(pins.items())), 'benchmark_prepared_rollouts': str(paths[0]),
        'benchmark_provenance': str(paths[1]), 'benchmark_native_current_values': str(paths[2]),
        'first_cycle_receipt': cycle, 'current_model_identity': model,
        'resolved_control_verdict': {'path': str(args.resolved_control_verdict.resolve()), 'sha256': args.resolved_control_verdict_sha},
        'branch_backend': gate['branch_backend'], 'diagnostic_runtime_profile': PROFILE,
        'root_restore_evaluation_authorized': True, 'diagnostic_optimizer_steps_per_arm': 1,
        'optimizer_admission': False, 'production_admission': False, 'input_consumption': False,
        'candidate_checkpoint_consumption': False, 'real_training_registry_mutation': False,
        'real_campaign_iteration_counter_mutation': False, 'comparison_tolerance': None,
        'selected_original_calls': 144, 'partial_workload': False, 'comparison_branches': list(ARMS),
        'diagnostic_source_review': review, 'diagnostic_source_packet_sha256': args.parent_packet_sha if args.execute else None,
        'shared_setup_seconds_charge': True, 'collection_cost': link(GROUP / 'result.json'),
        'serving_sync_in_observed_timer': False, 'rollout_generation_in_observed_timer': False}
    return manifest, validate_manifest_without_writing(manifest)


def actual_memory(owner):
    directory = Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/')
    return {'peak_bytes': int((directory / 'memory.peak').read_text()),
        'current_bytes': int((directory / 'memory.current').read_text()),
        'max_bytes': int((directory / 'memory.max').read_text()), 'cgroup': str(directory)}


def immutable_cycle_pins(artifact, manifest, arms):
    pins = dict(manifest['source_sha256'])
    # The unit remains live here. Only create-once root records and closed arm
    # payloads are immutable; logs and ROOT resource monitors close later.
    for name in ('manifest.json', 'parent_owned_v1.json', 'parent_admission_v1.json',
        'parent_actual_cycle_CPU_preflight.json', 'parent_launch_return_v1.json', 'launch.json'):
        path = artifact / name; pins[str(path.relative_to(R))] = p.sha(path)
    for file in (artifact / 'code_snapshot').rglob('*'):
        if file.is_file(): pins[str(file.relative_to(R))] = p.sha(file)
    for arm in ARMS:
        pins.update(arms[arm]['source_and_raw_proofs'])
        for name in ('arm_completion_untimed.json', 'arm_elapsed.json'):
            path = artifact / arm / name; pins[str(path.relative_to(R))] = p.sha(path)
    return dict(sorted(pins.items()))


def require_phase_rows(manifest, owner, arm, phase, output):
    rows, links = {}, {}
    expected_steps = 1 if phase == 'update' else 0
    for rank in range(6):
        path = output / f'rank_{rank}_result.json'; row = c.load(path)
        c.require(not (output / f'rank_{rank}_failure.json').exists()
            and row['status'] == ('diagnostic_update_export_reload_complete' if phase == 'update' else 'diagnostic_fresh_restore_complete')
            and row['rank'] == rank and row['arm'] == arm and row['phase'] == phase
            and row['optimizer_steps'] == expected_steps and row['invocation_id'] == owner['invocation_id']
            and row['worker_cgroup'] == '0::' + owner['control_group']
            and row['manifest_sha256'] == p.sha(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')
            and row['source_sha256'] == manifest['source_sha256'] and row['diagnostic_runtime_profile'] == PROFILE
            and row['production_admission'] is False and row['input_consumption'] is False,
            'Actual all6 phase result/source/owner/step mismatch')
        proc = Path('/proc') / str(row['worker_pid']) / 'stat'
        c.require(not proc.exists() or int(proc.read_text().rsplit(')', 1)[1].split()[19]) != row['worker_start_ticks'],
            'Preceding rank process has not closed')
        rows[str(rank)] = row; links[str(rank)] = link(path)
    c.require(len({(row['worker_pid'], row['worker_start_ticks']) for row in rows.values()}) == 6,
        'Six actual distinct phase rank processes required')
    return rows, links


def compare_completed(arms):
    baseline, candidate = arms['baseline'], arms['whole_cpu_cache_short_local_head8']
    for rank in map(str, range(6)):
        left, right = baseline['rows']['update'][rank], candidate['rows']['update'][rank]
        for key in ('adapter_sha256', 'optimizer_state', 'CPU_CUDA_RNG'):
            c.require(left[key] == right[key], 'Completed matched adapter/AdamW/RNG differs: ' + key)
        for key in ('adapter_sha256', 'optimizer_state', 'CPU_CUDA_RNG'):
            c.require(left['initial_state'][key] == right['initial_state'][key], 'Initial reconstructed states differ: ' + key)
        comparison = right['comparison_before_step']
        c.require(comparison['all_six_ranks_exact_equal'] is True
            and comparison['global_unequal_elements'] == 0 and comparison['global_max_abs_difference'] == 0
            and comparison['global_relative_l2_difference'] == 0
            and comparison['all6_original_losses_norm_forward_and240_buffers_exact'] is True,
            'Actual full144 byte-gradient/objective/output/buffer equality required')
        c.require(left['backward']['cache_profile']['prepared_buffers'] == right['backward']['cache_profile']['prepared_buffers']
            and left['backward']['actual_learner_selected_forward_outputs'] == right['backward']['actual_learner_selected_forward_outputs'],
            'Actual all240/alloriginal selected forward payloads differ')
        for arm, update in ((baseline, left), (candidate, right)):
            backward = update['backward']; parity = backward['original_native_audit']
            c.require(backward['complete_group_backward'] is True and backward['selected_original_calls'] == 144
                and backward['training_macro_rounds'] == backward['real_call_forwards'] == 24
                and len(backward['losses']) == len(backward['actual_learner_selected_forward_outputs']) == 24
                and backward['original_native_objective_loss_exact'] is True
                and backward['control_deterministic_algorithms'] is True and backward['control_deterministic_warn_only'] is False
                and len(backward['cache_profile']['prepared_buffers']) == 240
                and backward['cache_profile']['prepared_unique_bytes'] == 16535715840
                and parity['strict_native_current_behavior_parity_passed'] is True
                and (parity['calls'], parity['actions'], parity['nonempty_compaction_intervals']) == (144, 61527, 13)
                and parity['mean_limit'] == .02 and parity['max_limit'] == .1
                and math.isfinite(parity['mean_abs_error']) and parity['mean_abs_error'] <= .02
                and math.isfinite(parity['max_abs_error']) and parity['max_abs_error'] <= .1
                and math.isfinite(backward['grad_norm']) and backward['grad_norm'] > 0
                and update['initial_state']['historical_training_before_adapter_checksum'] == 'UNOBSERVED'
                and update['export_reload_exact'] is True and update['frozen_base_sentinels_unchanged'] is True
                and update['initial_AdamW_and_RNG_unchanged_through_backward'] is True
                and update['optimizer_state']['tensor_count'] > 0 and update['optimizer_state']['optimizer_step_values']
                and set(update['optimizer_state']['optimizer_step_values']) == {1.}
                and update['cache_closed_before_step']['whole_CPU_cache_scope_closed'] is True,
                'Complete original full144/native/all240/cache release scope required')
            c.require(update['cache_closed_before_step']['attention_config_restored_to_original_V8_before_step'] is True
                and backward['attention_config_restored_to_original_V8_before_step'] is True
                and backward['attention_backend'] == ('gemma_tiled_efficient_training_v8' if arm is baseline else 'gemma_short_local_head8_attention_v1'),
                'Explicit original baseline/combined candidate and pre-step V8 restoration required')
            restored = arm['rows']['restore'][rank]
            c.require(restored['CPU_CUDA_RNG_exact'] is True and restored['exported_vs_restored_scores_exact'] is True
                and all(restored[key] == update[key] for key in ('adapter_sha256', 'optimizer_state', 'CPU_CUDA_RNG')),
                'Actual fresh6 full saved-state restore differs')
        c.require(baseline['rows']['restore'][rank]['sampled_action_scores'] == candidate['rows']['restore'][rank]['sampled_action_scores'],
            'Cross-arm fresh restored full genuine segment scores differ')
    return {'all144_named_unclipped_gradients_exact': True, 'all144_original_losses_forward240_buffers_exact': True,
        'all6_initial_adapter_empty_AdamW_RNG_exact': True, 'all6_updated_adapter_AdamW_RNG_exact': True,
        'all6_fresh_restore_exact_each_arm_and_cross_arm_scores_exact': True, 'comparison_tolerance': None}


def verify_complete_cycle(spec):
    """Read the actual isolated cycle, its entire closure and all four raw phases.

    This is evidence for a separately authorized ROOT production qualification;
    it does not admit another policy state, larger input, serving or full32k.
    """
    report = c.checked(spec['path'], spec['sha256'])
    c.require(report['kind'] == RECEIPT_KIND and report['status'] == 'pass'
        and report['current_boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        and report['production_admission'] is False and report['input_consumption'] is False
        and report['candidate_checkpoint_consumption'] is False and report['real_training_registry_mutation'] is False
        and report['real_campaign_iteration_counter_mutation'] is False
        and report['diagnostic_runtime_profile'] == PROFILE
        and report['actual_workload'] == {'calls': 144, 'actions': 61527, 'intervals': 13,
            'rounds_per_rank': 24, 'max_combined': 8767, 'max_actions': 2032}
        and report['full32k_COMMON_cache_qualification'] is False
        and report['historical_training_before_adapter_checksum'] == 'UNOBSERVED',
        'Actual current-boot complete isolated BASE cycle with exact scope required')
    manifest = c.checked(report['manifest']['path'], report['manifest']['sha256'])
    owner = c.checked(report['parent_owned']['path'], report['parent_owned']['sha256'])
    artifact = Path(manifest['resource_request']['artifact_root'])
    c.require(Path(spec['path']).resolve() == artifact / 'matched_cycle_result.json'
        and Path(report['manifest']['path']).resolve() == artifact / 'manifest.json'
        and Path(report['parent_owned']['path']).resolve() == artifact / 'parent_owned_v1.json'
        and artifact.parent == G / 'experiments' and re.fullmatch(r'RESUMBASECYCLE[A-Z0-9]{1,32}', artifact.name)
        and manifest['kind'] == KIND and manifest['unit'] == owner['unit']
        and manifest['diagnostic_runtime_profile'] == PROFILE
        and manifest['resource_request']['host_ram_peak_gib_estimate'] == 160
        and manifest['resource_request']['host_ram_reserve_gib'] == 32,
        'Exact reviewed diagnostic namespace/owner/manifest required')
    review_gate(manifest['diagnostic_source_review'], manifest['diagnostic_source_packet_sha256'])
    frozen.control_gate.verify(manifest['resolved_control_verdict'])
    pins = report['source_and_raw_proofs']; c.verify_pins(pins)
    for relative, digest in manifest['source_sha256'].items():
        c.require(pins.get(relative) == digest, 'Complete actual cycle source closure differs')
    arms = {}
    for arm in ARMS:
        data = report['arms'][arm]; rows = {}
        memory = data['actual_memory']
        c.require(memory['peak_bytes'] <= 160 * 2**30 and memory['max_bytes'] == 192 * 2**30
            and memory['cgroup'] == str(Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/'))
            and data['complete_arm_elapsed_seconds'] > 0 and math.isfinite(data['complete_arm_elapsed_seconds'])
            and data['complete_arm_elapsed_seconds'] == (data['end_monotonic_ns'] - data['start_monotonic_ns']) / 1e9,
            'Actual full-cycle timer/cumulative192GiB owner peak qualification required')
        for phase in ('update', 'restore'):
            closed = data['phases'][phase]
            c.require(Path(closed['path']) == artifact / arm / (phase + '_closed.json')
                and pins.get(str(Path(closed['path']).relative_to(R))) == closed['sha256'],
                'Every actual phase closure must be explicitly pinned')
            closure = c.checked(closed['path'], closed['sha256'])
            c.require(closure['all6_passed'] is True and closure['torchrun_exit_code'] == 0
                and closure['manifest_sha256'] == report['manifest']['sha256']
                and closure['invocation_id'] == owner['invocation_id'] and set(closure['rank_results']) == {str(i) for i in range(6)},
                'Every actual six-rank phase must have closed successfully')
            rows[phase] = {}
            for rank in range(6):
                entry = closure['rank_results'][str(rank)]; path = artifact / arm / phase / f'rank_{rank}_result.json'
                c.require(Path(entry['path']) == path and pins.get(str(path.relative_to(R))) == entry['sha256'],
                    'Actual all24 rank results must be pinned')
                row = c.checked(path, entry['sha256'])
                c.require(row['rank'] == rank and row['arm'] == arm and row['phase'] == phase
                    and row['optimizer_steps'] == (1 if phase == 'update' else 0)
                    and row['manifest_sha256'] == report['manifest']['sha256'] and row['invocation_id'] == owner['invocation_id']
                    and row['worker_cgroup'] == '0::' + owner['control_group']
                    and row['source_sha256'] == manifest['source_sha256'] and row['diagnostic_runtime_profile'] == PROFILE,
                    'Actual saved all6 phase process/source/step identity differs')
                if phase == 'update':
                    gradients = row['diagnostic_gradients']; path = artifact / arm / 'update' / f'gradients-rank{rank}.safetensors'
                    c.require(Path(gradients['path']) == path and bool(gradients['named_local_gradients'])
                        and pins.get(str(path.relative_to(R))) == gradients['sha256'], 'Actual unclipped named gradient payload must be pinned')
                rows[phase][str(rank)] = row
        updates = {(row['worker_pid'], row['worker_start_ticks']) for row in rows['update'].values()}
        restores = {(row['worker_pid'], row['worker_start_ticks']) for row in rows['restore'].values()}
        c.require(len(updates) == len(restores) == 6 and not updates.intersection(restores), 'Actual fresh six-rank restore processes required')
        export = artifact / arm / 'updated'; metadata_path = export / 'diagnostic_state.json'
        c.require(str(metadata_path.relative_to(R)) in pins, 'Actual diagnostic export metadata must be pinned')
        metadata = c.checked(metadata_path, pins[str(metadata_path.relative_to(R))])
        adapter_manifest = c.load(export / 'adapter_manifest.json')
        c.require(metadata['kind'] == 'BASE_cache_matched_cycle_diagnostic_state_v1'
            and metadata['arm'] == arm and metadata['diagnostic_optimizer_updates'] == 1
            and metadata['source_sha256'] == manifest['source_sha256'] and metadata['diagnostic_runtime_profile'] == PROFILE
            and metadata['manifest_sha256'] == report['manifest']['sha256'] and metadata['invocation_id'] == owner['invocation_id']
            and metadata['adapter_sha256'] == adapter_manifest['tensor_sha256'] == rows['update']['0']['adapter_sha256']
            and adapter_manifest['safetensors_file_sha256'] == pins[str((export / 'adapter_model.safetensors').relative_to(R))]
            and metadata['production_admission'] is False and metadata['input_consumption'] is False
            and not {'contract', 'policy_version', 'updates_completed', 'applied_prepared_sha256'}.intersection(metadata)
            and set(metadata['rank_state_sha256']) == {str(rank) for rank in range(6)},
            'Actual original export files require truthful isolated metadata and physical adapter checksum')
        for rank in range(6):
            saved = metadata['rank_state_sha256'][str(rank)]
            c.require(set(saved) == {'optimizer', 'rng'} and saved == rows['update'][str(rank)]['rank_state_sha256']
                and all(pins.get(str((export / f'{name}-rank{rank}.pt').relative_to(R))) == digest for name, digest in saved.items()),
                'Actual all6 optimizer/RNG export payloads must be pinned and match their fresh restores')
        arms[arm] = {'rows': rows}
    c.require(compare_completed(arms) == report['exact_comparison'], 'Exact actual full144/update/resume outcomes differ')
    return {'report': report, 'manifest': manifest, 'owner': owner, 'arms': arms,
        'source_and_raw_proofs': {**pins, str(Path(spec['path']).relative_to(R)): spec['sha256']},
        'production_admission': False, 'qualified_model_state': 'initial_BASE_seed7_reconstruction_only',
        'qualified_max_combined_tokens': 8767, 'qualified_max_action_tokens': 2032}


def coordinator(path):
    entered = time.monotonic_ns(); manifest = c.load(path); artifact = Path(path).resolve().parent
    c.require(manifest['kind'] == KIND and artifact == G / 'experiments' / manifest['id']
        and manifest['coordinator_command'] == ['/usr/bin/python3', str(Path(__file__).resolve()), '--coordinator', '--manifest', str(path)]
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'Exact owned coordinator argv/workspace required')
    c.verify_pins(manifest['source_sha256'])
    review_gate(manifest['diagnostic_source_review'], manifest['diagnostic_source_packet_sha256'])
    frozen.control_gate.verify(manifest['resolved_control_verdict'])
    deadline = time.monotonic() + 30
    while not (artifact / 'parent_owned_v1.json').exists() and time.monotonic() < deadline: time.sleep(.1)
    owner = c.load(artifact / 'parent_owned_v1.json'); admission = c.load(artifact / 'parent_admission_v1.json')
    c.require(owner['main_pid'] == os.getpid() and owner['invocation_id'] == os.environ.get('INVOCATION_ID')
        and owner['control_group'] == Path('/proc/self/cgroup').read_text().strip().partition('0::')[2]
        and admission['root_authorized_once'] is True and admission['manifest_sha256'] == p.sha(path),
        'Original ROOT coordinator ownership/admission required')
    c.p.identity(c.p.Ops(), manifest['unit'], [manifest['coordinator_command']], invocation=owner['invocation_id'])
    shared = (time.monotonic_ns() - entered) / 1e9; arms = {}; global_deadline = time.monotonic() + manifest['resource_request']['timeout_seconds'] - shared - 90
    try:
        for arm in ARMS:
            arm_start = time.monotonic_ns(); root = artifact / arm; root.mkdir(mode=0o700)
            rows, phases, elapsed = {}, {}, {}
            for phase, worker, port in (('update', UPDATE, 29804), ('restore', RESTORE, 29805)):
                output = root / phase; output.mkdir(mode=0o700)
                command = [str(R / 'benchmarks/.venv/bin/torchrun'), '--nproc-per-node=6', '--max-restarts=0',
                    '--master-addr=127.0.0.1', '--master-port=' + str(port), str(worker), '--manifest', str(path), '--arm', arm]
                began = time.monotonic_ns()
                result = subprocess.run(command, cwd=R, env=os.environ.copy(), timeout=max(1, global_deadline - time.monotonic()))
                elapsed[phase + '_process_seconds'] = (time.monotonic_ns() - began) / 1e9
                c.require(result.returncode == 0, 'Actual ' + arm + '/' + phase + ' child failure; preserved without retry')
                rows[phase], links = require_phase_rows(manifest, owner, arm, phase, output)
                if phase == 'restore':
                    prior = {(row['worker_pid'], row['worker_start_ticks']) for row in rows['update'].values()}
                    c.require(not prior.intersection((row['worker_pid'], row['worker_start_ticks']) for row in rows['restore'].values()),
                        'Fresh6 restore reused actual update processes')
                closure = {'arm': arm, 'phase': phase, 'manifest_sha256': p.sha(path), 'invocation_id': owner['invocation_id'],
                    'torchrun_exit_code': result.returncode, 'all6_passed': True, 'rank_results': links}
                p.create(root / (phase + '_closed.json'), closure); phases[phase] = link(root / (phase + '_closed.json'))
            raw = {str(file.relative_to(R)): p.sha(file) for file in root.rglob('*') if file.is_file()}
            memory = actual_memory(owner)
            c.require(memory['peak_bytes'] <= 160 * 2**30 and memory['max_bytes'] == 192 * 2**30,
                'Actual complete unit peak192GiB/cap160GiB qualification failed')
            if arm == 'whole_cpu_cache_short_local_head8': compare_completed({**arms, arm: {'rows': rows}})
            completion = {'arm': arm, 'status': 'actual_training_update_export_fresh6_restore_complete',
                'phases': phases, 'source_and_raw_proofs': raw, 'actual_memory': memory,
                'timer_boundary': 'All child startup/init/audit/BWD/cache release/clip/step/export/reload/fresh6restore/teardown, payload hashing and this closed completion marker included.'}
            p.create(root / 'arm_completion_untimed.json', completion)
            arm_end = time.monotonic_ns(); seconds = (arm_end - arm_start) / 1e9
            summary_start = time.monotonic_ns()
            timed = {**completion, 'complete_arm_elapsed_seconds': seconds, 'start_monotonic_ns': arm_start,
                'end_monotonic_ns': arm_end, 'phase_process_seconds': elapsed,
                'shared_qualification_setup_seconds': shared, 'elapsed_charging_shared_setup_once': seconds + shared,
                'GPU_cost_reserved_by_actual_model': plan.gpu_cost(c.load(G / 'inventory/hardware.json'), seconds)}
            p.create(root / 'arm_elapsed.json', timed)
            timed['post_boundary_elapsed_summary_write_seconds'] = (time.monotonic_ns() - summary_start) / 1e9
            arms[arm] = {**timed, 'rows': rows}
        exact = compare_completed(arms)
        collection = c.checked(manifest['collection_cost']['path'], manifest['collection_cost']['sha256'])
        c.require(collection['status'] == 'complete_capture' and collection['terminal_attempts'] == 6
            and collection['wall_seconds'] == 2122.690619338, 'Actual identical captured collection cost required')
        original, candidate = (arms[arm]['complete_arm_elapsed_seconds'] for arm in ARMS)
        pins = immutable_cycle_pins(artifact, manifest, arms)
        p.create(artifact / 'matched_cycle_result.json', {'kind': RECEIPT_KIND, 'status': 'pass',
            'current_boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'manifest': link(path), 'parent_owned': link(artifact / 'parent_owned_v1.json'),
            'source_and_raw_proofs': dict(sorted(pins.items())), 'diagnostic_runtime_profile': PROFILE,
            'resolved_control_verdict': manifest['resolved_control_verdict'], 'exact_comparison': exact,
            'actual_workload': {'calls': 144, 'actions': 61527, 'intervals': 13, 'rounds_per_rank': 24,
                'max_combined': 8767, 'max_actions': 2032}, 'arms': {arm: {key: value for key, value in row.items() if key != 'rows'} for arm, row in arms.items()},
            'observed_timer_scope': 'Captured-input training cycle: launch/init/native audit/full144 backward/sole AdamW/export/reload/fresh6resume/teardown/charged diagnostic I/O. Rollout generation and serving sync excluded.',
            'actual_observed_training_cycle_half_elapsed': candidate <= original / 2,
            'elapsed_fraction': candidate / original, 'shared_setup_charged_elapsed_fraction': (candidate + shared) / (original + shared),
            'derived_pipeline_cost': {'kind': 'derived_sum_not_observed_whole_pipeline_timer',
                'identical_actual_collection_cost_seconds': collection['wall_seconds'], 'collection_receipt': manifest['collection_cost'],
                'baseline_seconds': original + shared + collection['wall_seconds'],
                'candidate_seconds': candidate + shared + collection['wall_seconds'],
                'half_elapsed': candidate + shared + collection['wall_seconds'] <= (original + shared + collection['wall_seconds']) / 2,
                'serving_sync_included': False, 'serving_sync_measured_seconds': None},
            'unit_GPU_lease_duration': 'ROOT watcher must capture actual owner terminal and complete lease duration after MainPID exits; reserved arm costs do not invent that later terminal.',
            'production_admission': False, 'input_consumption': False, 'candidate_checkpoint_consumption': False,
            'real_training_registry_mutation': False, 'real_campaign_iteration_counter_mutation': False,
            'historical_training_before_adapter_checksum': 'UNOBSERVED', 'initialization_label': 'both_fresh_seed7_reconstructions_actual_equal',
            'serving_sync_verified_by_this_diagnostic': False, 'full32k_COMMON_cache_qualification': False})
    except BaseException:
        p.create(artifact / 'matched_cycle_failure.json', {'kind': RECEIPT_KIND, 'status': 'failure',
            'error': traceback.format_exc(limit=40), 'production_admission': False,
            'input_consumption': False, 'actual_completed_arms': list(arms)})
        raise


def execute(manifest, ready):
    c.require(manifest['diagnostic_source_review'] is not None, 'Independent source review required')
    review_gate(manifest['diagnostic_source_review'], manifest['diagnostic_source_packet_sha256'])
    artifact = Path(manifest['resource_request']['artifact_root']); resources = c.live_preflight(manifest, artifact)
    artifact.mkdir(mode=0o700); p.create(artifact / 'manifest.json', manifest)
    p.create(artifact / 'parent_actual_cycle_CPU_preflight.json', ready)
    p.create(artifact / 'parent_admission_v1.json', {'root_authorized_once': True, 'manifest_sha256': p.sha(artifact / 'manifest.json'),
        'optimizer_admission': False, 'production_admission': False, 'diagnostic_optimizer_steps_per_arm': 1,
        'input_consumption': False, 'no_swap': True, **resources})
    owner = c.launch_owned(manifest, artifact, lambda owner: None, allowed=[manifest['coordinator_command']])
    return {'launched_once': True, 'original_owner': owner, 'diagnostic_only': True, 'input_consumption': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--coordinator', action='store_true')
    parser.add_argument('--manifest', type=Path); parser.add_argument('--parent-packet-sha')
    parser.add_argument('--id', default='RESUMBASECYCLE1')
    for name in ('first-cycle-receipt', 'resolved-control-verdict', 'source-review'):
        parser.add_argument('--' + name, type=Path); parser.add_argument('--' + name + '-sha')
    args = parser.parse_args()
    if args.coordinator:
        c.require(not args.execute and args.manifest is not None, 'Owned coordinator mode requires exact manifest')
        coordinator(args.manifest.resolve()); return
    manifest, ready = build(args)
    print(json.dumps(execute(manifest, ready) if args.execute else {'manifest': manifest, **ready}), flush=True)


if __name__ == '__main__': main()
