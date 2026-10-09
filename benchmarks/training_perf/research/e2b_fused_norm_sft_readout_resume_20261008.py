"""Default-off stdlib readout of the prospectively bounded six-update norm pilot.

Exact native-control reproduction binds repeated saved quality. Fused arithmetic
uses finite/objective/state coverage and a new common-native pooled66 NLL gate;
cross-arm hashes are diagnostics, never a requirement or a substitute for quality.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import struct
import sys
import threading
import time

import e2b_compact_pointer_sft_readout_resume_20261008 as joint
import e2b_compact_saved_quality_readout_resume_20261008 as quality

stats, base = joint.stats, joint.base
require, argument, archived = joint.require, joint.argument, joint.archived
HERE, ROOT = joint.HERE, joint.ROOT
ENTRY = str(HERE / 'e2b_fused_norm_sft_resume_20261008.py')
ENTRY_SHA = '7342af08859ca3f41c6bd0b1c6ffe931366609e0023e265c3c5977e45676a0b7'
QUALITY_SHA = '04403dccf8bb29b6078a488bbed4cf674b58323a8be7ad7baba01cecf0d0af41'
ADMITTED_CHANGES = {'dispatch_admitted', 'source_sha256', 'hold_reason', 'component_timing_admission'}


def protected_plan(plan, preparation):
    require(plan['dispatch_admitted'] is True and plan['hold_reason'] is None,
            'Pilot lacks explicit root admission')
    for key, value in preparation.items():
        if key not in ADMITTED_CHANGES:
            require(plan[key] == value, 'Frozen protected pilot contract differs: ' + key)
    extra = set(plan) - set(preparation)
    require(all(key == 'root_admission' or key.startswith('root_admission_') for key in extra),
            'Unexpected admitted pilot fields')
    require(all(plan['source_sha256'].get(path) == digest for path, digest in preparation['source_sha256'].items()),
            'Frozen pilot source closure was replaced')
    admission = plan['component_timing_admission']
    require(type(admission) is dict and set(admission) == {'path', 'sha256'},
            'Independent complete component timing admission required')
    return admission


def validate_norm(witnesses, arm, plan, digest, has_quality):
    require([item['rank'] for item in witnesses] == list(range(6)), 'Norm witness rank coverage differs')
    classes = ('1536_scale1', '256_scale1', '512_scale1', '256_scale0')
    for rank, item in enumerate(witnesses):
        active = arm == 'fused' and rank in plan['norm_candidate_ranks']
        require(item['schema'] == 'e2b_fused_norm_SFT_runtime_v1' and item['completed'] is True
            and item['norm_arm'] == arm and item['plan_sha256'] == digest and item['entry_sha256'] == ENTRY_SHA
            and item['kernel_sha256'] == plan['source_sha256'][plan['norm_kernel']]
            and item['candidate_active'] is active and item['original_norm_method_restored'] is True
            and item['original_composition_delegations'] == 1 and item['original_SFT_source_forks'] == 0
            and item['heldout_no_grad_uses_original_norm'] is True and item['unscaled512_uses_original_norm'] is True
            and item['automatic_promotion'] is False, 'Norm source/dispatch/restore witness differs')
        calls = item['calls']
        if not active:
            require(calls == {}, 'Native/inactive arm changed normalization')
        else:
            allowed = {'native_no_grad', 'native_unsupported'} | {
                phase + '_' + kind for phase in ('forward', 'backward') for kind in classes}
            require(set(calls) <= allowed and all(type(value) is int and value >= 0 for value in calls.values())
                and all(calls.get(phase + '_' + kind, 0) > 0 for phase in ('forward', 'backward') for kind in classes)
                and calls.get('native_unsupported', 0) > 0
                and (calls.get('native_no_grad', 0) > 0 if has_quality else calls.get('native_no_grad', 0) == 0),
                'Four supported norm classes/VJPs, unsupported native fallback or native heldout route missing')


def numerical_admission(item, plan, prespec):
    results = []
    for architecture, identity in (('sm89', (2, [8, 9])), ('sm120', (1, [12, 0]))):
        path = str(HERE / f'e2b-norm-fp64-readout-resume-20261008-{architecture}-result-v1.json')
        value, digest = archived(item, path)
        require(digest == prespec['numerical_results'][architecture]['sha256']
            and value['schema'] == 'e2b_norm_fp64_accuracy_readout_v1'
            and value['GPU_physical_id'] == identity[0] and value['GPU_capability'] == identity[1]
            and all(value[key] is True for key in ('native_qualified', 'candidate_qualified',
                'both_arms_all_initial_and_supplementary_gates_pass', 'eligible_for_component_timing'))
            and value['candidate_kernel_sha256'] == plan['source_sha256'][plan['norm_kernel']]
            and value['automatic_promotion'] is False and value['training_quality_evidence'] is False,
            'Architecture-specific prospective norm accuracy admission differs')
        results.append({'architecture': architecture, 'path': path, 'sha256': digest,
            'scope': 'Four retained selected-pointer/dense-backward incoming-gradient fixtures; sampled-row forward/local-VJP only'})
    return results


def validate_component(timing, plan, prespec):
    contract = prespec['component_timing_contract']
    require(timing['schema'] == contract['schema'] and timing['status'] == 'CONTROLLED_COMPONENT_TIMING_ADMITTED'
        and all(timing[key] is True for key in contract['required_flags'])
        and timing['source_sha256'][plan['norm_kernel']] == plan['source_sha256'][plan['norm_kernel']]
        and all(timing[key] is False for key in ('automatic_promotion', 'training_quality_qualified',
            'whole_input_numerical_bound', 'hardware_limit_proven', 'training_speedup_inferred')),
        'Independent complete component timing admission differs')
    require([(device['physical_GPU'], device['capability']) for device in timing['devices']]
        == [(2, [8, 9]), (1, [12, 0])], 'Both separate component architecture scopes required')
    for device in timing['devices']:
        require(device['UUID'] == plan['uuids'][device['physical_GPU']]
            and {case['kind'] for case in device['cases']} == {'hidden', 'local_query', 'global_query', 'local_value'}
            and len(device['cases']) == 4, 'Complete component case/device identity differs')
        for case in device['cases']:
            summary = case['independently_recomputed_summary']
            require(case['early_stopped_clearly_slower'] is False and summary['ABBA_cycles'] == 3
                and summary['complete_calls_per_arm'] == 768
                and all(math.isfinite(summary['native_over_candidate'][metric])
                    and summary['native_over_candidate'][metric] > 1
                    for metric in ('cuda_event_ms', 'synchronized_wall_ms'))
                and case['median_complete_cost_lower_in_both_measures'] is True,
                'All eight complete-cost component cases must improve before SFT pilot')


def admit(item, arm, prespec):
    joint.validate_receipt(item)
    require(str(item['path']) == prespec['jobs'][arm], 'Wrong prospectively selected pilot job')
    manifest_pin = prespec['manifests'][arm]
    manifest = quality.pinned(manifest_pin['path'], manifest_pin['sha256'])
    require(all(item['job'][key] == value for key, value in manifest.items()), 'Actual job differs from frozen v3 manifest')
    command = item['job']['command']
    plan_path = argument(command, 'plan')
    require(plan_path == prespec['admitted_plans'][arm], 'Wrong pilot admitted plan')
    require(command == [str(ROOT / 'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6',
        '--', ENTRY, '--run', '--plan', plan_path, '--norm-arm', arm, '--output', '{output}'], 'Actual norm pilot command differs')
    preparation = stats.read(Path(prespec['preparations'][arm]['path']))
    require(stats.sha(Path(prespec['preparations'][arm]['path'])) == prespec['preparations'][arm]['sha256'], 'Pilot preparation changed')
    plan, digest = archived(item, plan_path)
    require(digest == prespec['admitted_plan_sha256'][arm], 'Actual archived v3 pilot plan differs')
    component = protected_plan(plan, preparation)
    require(plan['norm_arm'] == arm and plan['schema'] == 'e2b_fused_norm_SFT_preparation_v1'
        and plan['protocol'] == joint.PROTOCOL and plan['automatic_promotion'] is False
        and item['job']['source_sha256'][ENTRY] == ENTRY_SHA
        and item['job']['source_sha256'] == dict(plan['source_sha256'], **{plan_path: digest}), 'Pilot source/protocol closure differs')
    for key, value in preparation['resources'].items():
        require(item['job'][key] == value, 'Pilot resources changed: ' + key)
    require(item['job']['kind'] == 'performance' and item['job']['diagnostic_timing'] is False
        and item['job']['environment'] == {} and item['launch']['uuids'] == plan['uuids'], 'Controlled workload allocation differs')
    expected, rows, layers = joint.verify_training(item, plan)
    original = joint.original_arguments(item, plan)
    has_quality = True
    require(argument(original, 'quality-inputs') == plan['quality_policy']['fixture']
        and argument(original, 'quality-inputs-sha256') == QUALITY_SHA
        and item['quality'] == item['result']['heldout_quality'] and set(item['quality']) == {'initial', 'update6'},
        'Both arms need matched native initial/update6 scoring before/after ROI')
    require(plan['quality_policy'] == prespec['quality_policy'], 'Prospective norm quality policy differs')
    for rank_rows in rows:
        require(all(row['nonzero_lora_a_gradient_count'] > 0 for row in rank_rows[2:]), 'Later LoRA A gradients are absent')
    pointer = [stats.read(item['path'] / f'worker/pointer-product-runtime-rank{rank}.json') for rank in range(6)]
    compact = [stats.read(item['path'] / f'worker/compact-runtime-rank{rank}.json') for rank in range(6)]
    composition = [stats.read(item['path'] / f'worker/compact-pointer-runtime-rank{rank}.json') for rank in range(6)]
    norm = [stats.read(item['path'] / f'worker/fused-norm-runtime-rank{rank}.json') for rank in range(6)]
    joint.verify_compact(compact, 'compact', digest, original, rows, layers)
    for rank, witness in enumerate(pointer):
        active = rank in (2, 3, 4)
        require(witness['rank'] == rank and witness['arm'] == 'pointer' and witness['completed'] is True
            and witness['plan_sha256'] == digest and witness['actual_original_SFT_argv'] == original
            and (witness['QK_calls'], witness['dP_calls']) == ((layers * 14, layers * 7) if active else (0, 0)),
            'Inherited selected pointer coverage differs')
        wanted = {(op, tokens, (256, 2048, 1)) for op in ('QK', 'dP') for tokens in {row['input_tokens'] for row in rows[rank]}} if active else set()
        require({(value['operation'], value['tokens'], tuple(value['operand_stride'])) for value in witness['live_layouts']} == wanted,
            'Pointer actual local geometry differs')
        composed = composition[rank]
        require(composed['schema'] == 'e2b_compact_pointer_composition_runtime_v1' and composed['rank'] == rank
            and composed['arm'] == 'compact' and composed['completed'] is True and composed['plan_sha256'] == digest
            and composed['entry_source_sha256'] == joint.ENTRY_SHA and composed['original_SFT_delegations'] == 1
            and composed['original_SFT_source_forks'] == 0 and composed['pointer_products_enabled_in_both_arms'] is True
            and composed['compact_backward_enabled'] is True and composed['automatic_promotion'] is False,
            'Inherited compact/pointer delegation differs')
    validate_norm(norm, arm, plan, digest, has_quality)
    require(component['path'] in plan['source_sha256'] and plan['source_sha256'][component['path']] == component['sha256'],
        'Component readout was not pinned before pilot dispatch')
    timing, timing_sha = archived(item, component['path'])
    require(component == prespec['component_timing_admission'] and timing_sha == component['sha256'],
        'Prospective component timing result changed')
    validate_component(timing, plan, prespec)
    return plan, expected, {'pointer': pointer, 'compact': compact, 'composition': composition, 'norm': norm,
        'norm_numerical_admission': numerical_admission(item, plan, prespec), 'component_timing_admission': component}


def tensor_payload_hashes(path, header):
    result = {}
    with path.open('rb') as stream:
        base_offset = 8 + struct.unpack('<Q', stream.read(8))[0]
        for name, tensor in header.items():
            start, end = tensor['data_offsets']
            stream.seek(base_offset + start)
            digest, remaining = hashlib.sha256(), end - start
            while remaining:
                block = stream.read(min(1 << 20, remaining))
                require(block, 'Truncated tensor payload')
                digest.update(block); remaining -= len(block)
            result[name] = digest.hexdigest()
    return result


def state_inventory(item, expected):
    names = list(expected)
    require(len(names) == 100, 'Exactly100 trainable LoRA parameters required')
    full_path = item['path'] / 'worker/adapters.full.safetensors'
    full, _ = joint.tensor_file(full_path)
    require(set(full) == set(expected) and all(full[name]['dtype'] == 'BF16' and full[name]['shape'] == shape
        for name, shape in expected.items()), 'Full finite100-adapter geometry differs')
    full_payloads = tensor_payload_hashes(full_path, full)
    result = {'full_adapters': {'path': str(full_path), 'sha256': stats.sha(full_path), 'parameter_count': 100, 'finite': True}, 'ranks': []}
    wanted = {f'parameter_{index}' for index in range(100)} | {
        f'optimizer_{index}_{label}' for index in range(100) for label in ('step', 'exp_avg', 'exp_avg_sq')}
    for rank in range(6):
        meta = stats.read(item['path'] / f'worker/rank{rank}.training-state.json')
        require(meta['format'] == 'sft_local_adapter_adam_state_v1' and meta['rank'] == rank
            and meta['world_size'] == 6 and meta['parameter_names'] == names
            and meta['full_adapter_file'] == 'adapters.full.safetensors' and set(meta['tensors']) == wanted,
            'Every-rank Adam metadata coverage differs')
        state_path = item['path'] / f'worker/rank{rank}.training-state.safetensors'
        state, steps = joint.tensor_file(state_path)
        require(set(state) == wanted and len(steps) == 100 and all(value == 6. for value in steps.values()), 'Every-rank Adam6 coverage differs')
        hashes = tensor_payload_hashes(state_path, {f'parameter_{index}': state[f'parameter_{index}'] for index in range(100)})
        for index, name in enumerate(names):
            require(hashes[f'parameter_{index}'] == full_payloads[name], 'Final local adapter differs from scored full adapter')
            for label in ('parameter', 'step', 'exp_avg', 'exp_avg_sq'):
                key = f'parameter_{index}' if label == 'parameter' else f'optimizer_{index}_{label}'
                shape, dtype = ([], 'F32') if label == 'step' else (expected[name], 'BF16')
                record = meta['tensors'][key]
                require(state[key]['shape'] == shape and state[key]['dtype'] == dtype
                    and record['parameter_name'] == name and record['global_shape'] == record['local_shape'] == shape
                    and record['distributed'] is False
                    and record['dtype'] == ('torch.float32' if label == 'step' else 'torch.bfloat16')
                    and (label == 'parameter' or record['optimizer_key'] == label), 'Adam state shape/dtype/name binding differs')
        grad_path = item['path'] / f'worker/rank{rank}.gradients.safetensors'
        gradient, _ = joint.tensor_file(grad_path)
        require(set(gradient) == {f'parameter_{index}' for index in range(100)} and all(
            gradient[f'parameter_{index}']['dtype'] == 'BF16' and gradient[f'parameter_{index}']['shape'] == expected[name]
            for index, name in enumerate(names)), 'Every-rank finite final gradient coverage differs')
        result['ranks'].append({'rank': rank, 'training_state_sha256': stats.sha(state_path),
            'final_gradient_sha256': stats.sha(grad_path), 'finite': True, 'Adam_step': 6,
            'Adam_tensor_count': 400, 'gradient_tensor_count': 100, 'parameters_equal_full_scored_adapter': True})
    return result


def diagnostic_changes(control, candidate, states):
    changes = []
    for left, right in zip(control['result']['per_rank'], candidate['result']['per_rank']):
        for a, b in zip(left['rows'], right['rows']):
            changed = [key for key in joint.TRAJECTORY if a[key] != b[key]]
            if changed:
                changes.append({'rank': left['rank'], 'repetition': a['repetition'], 'changed_fields': changed,
                    'loss_delta': b['global_loss_contribution'] - a['global_loss_contribution'],
                    'reduced_gradient_bytes_equal': a['gradient_sha256'] == b['gradient_sha256']})
    return {'gate': False, 'scope': 'Arithmetic-changing norm; cross-arm hashes/losses diagnose effects, not accuracy/quality',
        'changed_rank_rows': changes, 'full_adapter_bytes_equal': states['native']['full_adapters']['sha256'] == states['fused']['full_adapters']['sha256'],
        'ranks': [{'rank': rank, 'Adam_bytes_equal': a['training_state_sha256'] == b['training_state_sha256'],
            'final_gradient_bytes_equal': a['final_gradient_sha256'] == b['final_gradient_sha256']}
            for rank, (a, b) in enumerate(zip(states['native']['ranks'], states['fused']['ranks']))]}


def quality_analysis(control, candidate, baseline_rows, fixture, fixture_sha):
    records = {}
    for arm, item in (('native', control), ('fused', candidate)):
        require(set(item['quality']) == {'initial', 'update6'}
            and item['quality'] == item['result']['heldout_quality'], 'Matched initial/final scorer result differs')
        records[arm] = {label: quality.quality_rows(value, fixture, fixture_sha) for label, value in item['quality'].items()}
    def exact_rows(left, right):
        return all(all(a[key] == b[key] for key in quality.RECORD_KEYS) for a, b in zip(left, right)) and len(left) == len(right) == 66
    require(exact_rows(records['native']['update6'], baseline_rows), 'All66 control final scores must exactly repeat retained compact_saved')
    require(exact_rows(records['native']['initial'], records['fused']['initial']), 'Common initial native scores must agree exactly')
    populations = {
        'expanded66': quality.population(records['native']['update6'], records['fused']['update6'], 'Primary NEW norm pilot, expanded66 tasks/43 repositories'),
        'old44': quality.population(records['native']['update6'][:44], records['fused']['update6'][:44], 'Diagnostic NEW norm contrast within original44 tasks/23 repositories'),
        'fresh22': quality.population(records['native']['update6'][44:], records['fused']['update6'][44:], 'Diagnostic NEW norm contrast within fresh22 tasks/20 repositories')}
    require(populations['expanded66']['repo_bootstrap']['clusters'] == 43
        and populations['old44']['repo_bootstrap']['clusters'] == 23
        and populations['fresh22']['repo_bootstrap']['clusters'] == 20, 'Prospective repository populations differ')
    return {'primary_gate': 'expanded66', 'new_norm_primary_noninferiority_supported': populations['expanded66']['supported'],
        'role_mapping': {'selected': 'new native norm control update6 (exact retained compact_saved repeat)', 'compact': 'new fused norm update6'},
        'populations': populations, 'candidate_initial': quality.aggregate(records['fused']['initial']),
        'candidate_update6': quality.aggregate(records['fused']['update6']), 'control_initial': quality.aggregate(records['native']['initial']),
        'control_update6': quality.aggregate(records['native']['update6']), 'raw_both_arm_initial_and_update6_records': records,
        'all66_control_update6_records_exact_retained_compact_saved': True, 'all66_initial_records_exact_between_arms': True,
        'physical_forward_calls': 264, 'physical_forward_calls_per_arm': 132, 'padding_forward_calls': 0,
        'scope': 'One seed and six updates; native teacher-forced holdout NLL, no repair or convergence test',
        'original_compact_old44_verdict': 'INCONCLUSIVE_UNCHANGED', 'original_strict_compact_numerical_qualified': False}


def analyze(prespec):
    pairs, plans, expected, witnesses, states = {}, {}, {}, {}, {}
    for arm in ('native', 'fused'):
        pairs[arm] = stats.load_job(Path(prespec['jobs'][arm]))
        plans[arm], expected[arm], witnesses[arm] = admit(pairs[arm], arm, prespec)
        states[arm] = state_inventory(pairs[arm], expected[arm])
    control, candidate = pairs['native'], pairs['fused']
    joint.compare_identity(control, candidate)
    require(expected['native'] == expected['fused']
        and joint.training_argv(plans['native']['sft_arguments']) == joint.training_argv(plans['fused']['sft_arguments']), 'Matched training graph/factory argv differs')
    for key in ('gpus', 'cpu_threads', 'worker_threads', 'max_ram_gib', 'max_gpu_memory_mib',
                'environment', 'timeout_seconds', 'kind', 'diagnostic_timing', 'decision'):
        require(control['job'][key] == candidate['job'][key], 'Matched resource/workload scope differs: ' + key)
    for key in ('boot_id', 'loaded_driver', 'uuids', 'environment', 'cores'):
        require(control['launch'][key] == candidate['launch'][key], 'Actual controlled environment differs: ' + key)
    require(datetime.fromisoformat(control['receipt']['finished_utc']) <= datetime.fromisoformat(candidate['launch']['started_utc']), 'Controlled arms overlap')
    require(sum(item['receipt']['wall_seconds'] for item in pairs.values()) <= 180, 'Whole pilot exceeds frozen pair cap')
    retained_path = Path(prespec['reference_job'])
    reference = stats.load_job(retained_path)
    anchor = quality.pinned(prespec['reference_admission']['path'], prespec['reference_admission']['sha256'])
    require(anchor['status'] == 'EXACT_RESPECTIVE_SIX_UPDATE_TRAJECTORIES_AND_COMPLETE_STATES_VERIFIED'
        and anchor['exact_reference_links']['compact']['new_job'] == str(retained_path)
        and anchor['original_strict_compact_numerical_qualified'] is False
        and anchor['automatic_promotion'] is False, 'Retained reference lacks exact6/limited-scope qualification')
    for file in ('job.json', 'launch.json', 'receipt.json', 'worker/result.json'):
        path = retained_path / file
        require(stats.sha(path) == anchor['evidence_sha256'][str(path)], 'Retained reference archive/result binding differs')
    joint.compare_trajectory(reference, control)
    exact = joint.verify_states(reference, control, expected['native'])
    retained_quality = quality.pinned(prespec['saved_quality_admission']['path'], prespec['saved_quality_admission']['sha256'])
    require(retained_quality['status'] == 'PASS_SAVED_ADAPTER_EVALUATION_INTEGRITY_AND_BOTH_PROSPECTIVE_POPULATION_GATES'
        and retained_quality['automatic_promotion'] is False
        and retained_quality['population_results']['old44']['within_point_and_upper95_margin'] is False
        and retained_quality['saved_adapter_files']['compact_saved']['tensor_count'] == 100
        and retained_quality['saved_adapter_files']['compact_saved']['file_sha256'] == states['native']['full_adapters']['sha256']
        == exact['full_adapters']['new_sha256'], 'Control quality reuse lacks byte-exact saved adapter binding')
    raw_baseline = Path(prespec['baseline_quality_path'])
    require(stats.sha(raw_baseline) == retained_quality['evidence_sha256'][str(raw_baseline)], 'Retained raw quality binding differs')
    fixture = quality.pinned(prespec['quality_policy']['fixture'], QUALITY_SHA)
    baseline_rows = quality.quality_rows(stats.read(raw_baseline)['compact_saved'], fixture, QUALITY_SHA)
    scored = quality_analysis(control, candidate, baseline_rows, fixture, QUALITY_SHA)
    loops = [item['result']['measured_loop'] for item in (control, candidate)]
    return {'schema': 'e2b_fused_norm_SFT_pilot_readout_v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'PILOT_NATIVE_NLL_NONINFERIORITY_SUPPORTED' if scored['new_norm_primary_noninferiority_supported'] else 'PILOT_NATIVE_NLL_GATE_FAILED_OR_INCONCLUSIVE',
        'automatic_promotion': False, 'GPU_calls': 0,
        'exact_native_control': {'reference_job': str(retained_path), 'all42_loss_gradient_rows_exact': True,
            'all6_aggregate_losses_exact': True, 'full100adapters_all_rank400Adam_and100finalgradients_bytes_exact': True, 'export_evidence': exact},
        'runtime_witnesses': witnesses, 'state_inventory': states,
        'cross_arm_diagnostics': diagnostic_changes(control, candidate, states), 'quality': scored,
        'saved_native_quality_binding': {'eligible_after_exact_state': True, 'new_control_forwards': 132,
            'reason': 'Matched initial scorer work before ROI and exact control score reproduction; original zero-rescore draft never dispatched',
            'compact_saved_sha256': states['native']['full_adapters']['sha256'], 'admission_sha256': prespec['saved_quality_admission']['sha256']},
        'performance': {'native_control': loops[0], 'fused_candidate': loops[1],
            'throughput_change_pct': 100 * (loops[1]['input_tokens_per_second'] / loops[0]['input_tokens_per_second'] - 1),
            'training_time_change_pct': 100 * (loops[1]['seconds'] / loops[0]['seconds'] - 1),
            'training_energy_change_pct': 100 * (loops[1]['joules'] / loops[0]['joules'] - 1),
            'joules_per_input_token': [loop['joules'] / 274440 for loop in loops],
            'joules_per_target_token': [loop['joules'] / 4679 for loop in loops],
            'positive_throughput_gain': loops[1]['seconds'] < loops[0]['seconds'],
            'scope': 'Six measured updates only, covering maxrank interval and six-board NVML cumulative energy; excludes quality/setup/warmup/export'},
        'observed_quality_target': stats.observed_target(scored['control_initial']['nll'], scored['control_update6']['nll'],
            scored['candidate_update6']['nll'], .01, loops[0], loops[1], candidate_initial=scored['candidate_initial']['nll']),
        'protocol': joint.PROTOCOL, 'useful_training_FLOPs': 2530043430322176,
        'nominal_dense_BF16_TF_s_reference': 1124.1, 'norm_training_quality_pilot_supported': scored['new_norm_primary_noninferiority_supported'],
        'original_strict_compact_numerical_qualified': False, 'original_compact_old44_quality': 'INCONCLUSIVE_UNCHANGED',
        'evidence_sha256': {str(path): stats.sha(path) for item in pairs.values() for path in
            [item['path'] / name for name in ('job.json', 'launch.json', 'receipt.json', 'worker/result.json')]
            + ([item['path'] / 'worker/quality.json'] if item['quality'] is not None else [])},
        'limits': ['One matched six-update seed, original assignment and expanded66 holdout; no convergence, repair-quality or physics-limit claim.',
            'Pooled66/43repo point and paired repository upper95 are the NEW norm primary gate; old44/fresh22 norm contrasts are diagnostics, original compact old44 verdict unchanged.',
            'Repository bootstrap covers holdout sampling only, not training-seed replication or guaranteed finite-sample coverage.',
            'Retained norm FP64 gates cover four selected-pointer/dense-backward operand cases on each architecture; no universal or combined compact-input gradient proof.',
            'Norm cross-arm losses/weights need not equal; finite full state/objective witnesses, operation evidence and heldout quality remain separate.',
            'Both arms score initial/update6 with the unchanged native scorer; identical initial records and exact saved final control scores are required, all scoring outside ROI.',
            'Only initial/update6 quality checkpoints observed. No exact crossing-time interpolation or convergence equivalence; useful MFU is a nominal reference, not hardware closure.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'framework_imports': [], 'payload_reads': 0, 'automatic_promotion': False}))
        return
    require(args.plan and args.output and not args.output.exists(), 'Declare sealed prospective plan and new result')
    prespec = stats.read(args.plan)
    require(prespec['dispatch_admitted'] is True and prespec['schema'] == 'e2b_fused_norm_SFT_readout_preparation_v1', 'CPU readout not admitted')
    require(stats.sha(Path(__file__)) == prespec['reader_sha256'], 'Reader differs from prespecification')
    for path, digest in prespec['source_sha256'].items():
        require(stats.sha(Path(path)) == digest, 'Pinned reader/helper source differs')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.sched_setaffinity(0, {46, 47})
    began, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic() - began > 110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2 * 1024**3:
                os._exit(86)
    watcher = threading.Thread(target=guard, daemon=True); watcher.start()
    result = analyze(prespec)
    stop.set(); watcher.join(timeout=1)
    require('torch' not in sys.modules and 'numpy' not in sys.modules, 'Framework entered stdlib CPU reader')
    result['reader_plan_sha256'] = stats.sha(args.plan)
    result['CPU_resources'] = {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'RAM_cap_GiB': 2, 'worker_timeout_seconds': 110,
        'framework_imports': [], 'GPU_calls': 0, 'raw_framework_tensor_loads': 0}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': result['status'], 'output': str(args.output), 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__':
    main()
