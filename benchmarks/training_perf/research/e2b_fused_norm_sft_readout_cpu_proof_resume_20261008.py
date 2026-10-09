"""Stdlib synthetic tests; no new pilot output, tensor or metric is opened."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time

import e2b_fused_norm_sft_readout_resume_20261008 as r

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'e2b-fused-norm-sft-readout-resume-20261008-cpu-proof-v1.json'
checks = []


def passed(name, action):
    action()
    checks.append({'name': name, 'pass': True})


def rejected(name, action):
    try:
        action()
    except (ValueError, KeyError, IndexError, TypeError):
        checks.append({'name': name, 'pass': True})
        return
    raise AssertionError('Invalid synthetic fixture accepted: ' + name)


def safefile(path, tensors):
    header, chunks, position = {}, [], 0
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {'dtype': dtype, 'shape': shape, 'data_offsets': [position, position + len(payload)]}
        chunks.append(payload); position += len(payload)
    raw = json.dumps(header, separators=(',', ':')).encode()
    path.write_bytes(struct.pack('<Q', len(raw)) + raw + b''.join(chunks))


def main():
    began = time.monotonic()
    os.sched_setaffinity(0, {46, 47})
    if OUTPUT.exists():
        raise ValueError('Create-only CPU proof')
    preparation = {'dispatch_admitted': False, 'hold_reason': 'held', 'source_sha256': {'frozen': 'a'},
        'component_timing_admission': None, 'math': {'eps': 1e-6}, 'resources': {'timeout_seconds': 90}}
    admitted = {**copy.deepcopy(preparation), 'dispatch_admitted': True, 'hold_reason': None,
        'component_timing_admission': {'path': 'timing', 'sha256': 't'}, 'source_sha256': {'frozen': 'a', 'extra': 'b'},
        'root_admission': {'scope': 'explicit'}}
    passed('root_appended_fields_and_source_superset_only', lambda: r.protected_plan(admitted, preparation))
    for name, edit in (
        ('unadmitted_pilot', lambda x: x.update(dispatch_admitted=False)),
        ('source_replacement', lambda x: x['source_sha256'].update(frozen='changed')),
        ('resource_relaxation', lambda x: x['resources'].update(timeout_seconds=180)),
        ('changed_math', lambda x: x['math'].update(eps=1e-5)),
        ('unknown_admission_field', lambda x: x.update(new_math=True)),
        ('missing_independent_timing', lambda x: x.update(component_timing_admission=None))):
        bad = copy.deepcopy(admitted); edit(bad)
        rejected(name, lambda bad=bad: r.protected_plan(bad, preparation))
    plan = {'norm_kernel': 'kernel', 'source_sha256': {'kernel': 'k'}, 'uuids': ['u' + str(i) for i in range(6)],
        'norm_candidate_ranks': list(range(6))}
    component = {'schema': 'e2b_fused_norm_timing_independent_readout_v1', 'status': 'CONTROLLED_COMPONENT_TIMING_ADMITTED',
        'source_sha256': {'kernel': 'k'}, 'all_raw_event_and_wall_summaries_recomputed': True,
        **{key: False for key in ('automatic_promotion', 'training_quality_qualified', 'whole_input_numerical_bound',
            'hardware_limit_proven', 'training_speedup_inferred')}, 'devices': []}
    for physical, capability in ((2, [8, 9]), (1, [12, 0])):
        component['devices'].append({'physical_GPU': physical, 'capability': capability, 'UUID': plan['uuids'][physical],
            'cases': [{'kind': kind, 'early_stopped_clearly_slower': False, 'median_complete_cost_lower_in_both_measures': True,
                'independently_recomputed_summary': {'ABBA_cycles': 3, 'complete_calls_per_arm': 768,
                    'native_over_candidate': {'cuda_event_ms': 2., 'synchronized_wall_ms': 2.}}}
                for kind in ('hidden', 'local_query', 'global_query', 'local_value')]})
    prespec = {'component_timing_contract': {'schema': component['schema'], 'required_flags': ['all_raw_event_and_wall_summaries_recomputed']}}
    passed('independent_eight_case_complete_timing_admission', lambda: r.validate_component(component, plan, prespec))
    for name, edit in (
        ('missing_architecture', lambda x: x['devices'].pop()),
        ('wrong_component_UUID', lambda x: x['devices'][1].update(UUID='wrong')),
        ('missing_component_case', lambda x: x['devices'][0]['cases'].pop()),
        ('slower_complete_wall', lambda x: x['devices'][0]['cases'][0]['independently_recomputed_summary']['native_over_candidate'].update(synchronized_wall_ms=.9)),
        ('earlystop_component', lambda x: x['devices'][1]['cases'][3].update(early_stopped_clearly_slower=True)),
        ('incorrect_component_kernel', lambda x: x['source_sha256'].update(kernel='other')),
        ('implicit_promotion', lambda x: x.update(automatic_promotion=True))):
        bad = copy.deepcopy(component); edit(bad)
        rejected(name, lambda bad=bad: r.validate_component(bad, plan, prespec))
    def witnesses(arm):
        calls = {phase + '_' + kind: 1 for phase in ('forward', 'backward')
                 for kind in ('1536_scale1', '256_scale1', '512_scale1', '256_scale0')}
        return [{'schema': 'e2b_fused_norm_SFT_runtime_v1', 'rank': rank, 'completed': True, 'norm_arm': arm,
            'plan_sha256': 'p', 'entry_sha256': r.ENTRY_SHA, 'kernel_sha256': 'k', 'candidate_active': arm == 'fused',
            'original_norm_method_restored': True, 'original_composition_delegations': 1, 'original_SFT_source_forks': 0,
            'heldout_no_grad_uses_original_norm': True, 'unscaled512_uses_original_norm': True, 'automatic_promotion': False,
            'calls': {**calls, 'native_no_grad': 22, 'native_unsupported': 1} if arm == 'fused' else {}} for rank in range(6)]
    passed('all_six_fused_norm_types_and_native_fallbacks', lambda: r.validate_norm(witnesses('fused'), 'fused', plan, 'p', True))
    passed('native_control_never_changes_norm', lambda: r.validate_norm(witnesses('native'), 'native', plan, 'p', True))
    for name, edit in (
        ('missing_norm_rank', lambda x: x.pop()),
        ('missing_global_512_VJP', lambda x: x[1]['calls'].update(backward_512_scale1=0)),
        ('changed_heldout_norm', lambda x: x[2].update(heldout_no_grad_uses_original_norm=False)),
        ('unrestored_norm_method', lambda x: x[3].update(original_norm_method_restored=False)),
        ('norm_sourcefork', lambda x: x[4].update(original_SFT_source_forks=1)),
        ('missing_native_unsupported', lambda x: x[5]['calls'].update(native_unsupported=0))):
        bad = witnesses('fused'); edit(bad)
        rejected(name, lambda bad=bad: r.validate_norm(bad, 'fused', plan, 'p', True))
    bad = witnesses('native'); bad[0]['calls'] = {'forward_256_scale1': 1}
    rejected('fused_norm_in_native_control', lambda: r.validate_norm(bad, 'native', plan, 'p', True))
    fixture = {'format': 'sft_quality_eval_v1', 'role': 'evaluation_only', 'examples': []}
    for index in range(66):
        repo = 'old' + str(index % 23) if index < 44 else 'fresh' + str((index - 44) % 20)
        fixture['examples'].append({'example_id': 'e' + str(index), 'source': {'instance_id': 'i' + str(index), 'repo': repo},
            'family': 'SWE', 'input_ids': [1, 2, 3], 'loss_start': 2, 'target_tokens': 1, 'evaluation_only': True})
    fixture.update(global_input_tokens=198, global_target_tokens=66, unique_instances=66,
        tokens_and_masks_sha256=r.quality.token_digest(fixture['examples']))
    def raw(nll):
        records = [{'example_id': e['example_id'], 'instance_id': e['source']['instance_id'], 'repo': e['source']['repo'],
            'family': e['family'], 'rank': i % 6, 'evaluation_index': i, 'padding': False, 'physical_target_tokens': 1,
            'target_tokens': 1, 'input_tokens': 3, 'nll_sum': nll} for i, e in enumerate(fixture['examples'])]
        return records, {'inputs_sha256': r.QUALITY_SHA,
            'scope': 'Common-native teacher-forced NLL; evaluation time/energy excluded from training loop',
            'score': r.quality.aggregate(records), 'per_rank': [{'rank': rank, 'records': records[rank::6]} for rank in range(6)]}
    baseline, final = raw(2.)
    _, initial = raw(2.5)
    _, changed = raw(2.005)
    def item(initial_value, final_value):
        scores = {'initial': initial_value, 'update6': final_value}
        return {'quality': scores, 'result': {'heldout_quality': scores}}
    control, candidate = item(initial, final), item(initial, changed)
    scored = r.quality_analysis(control, candidate, baseline, fixture, r.QUALITY_SHA)
    passed('new_pooled66_gate_and_old_fresh_diagnostics_with_retained_verdict', lambda: r.require(
        scored['new_norm_primary_noninferiority_supported'] and scored['physical_forward_calls'] == 264
        and scored['original_strict_compact_numerical_qualified'] is False
        and scored['original_compact_old44_verdict'] == 'INCONCLUSIVE_UNCHANGED', 'Quality role/gate changed'))
    _, worse = raw(2.02)
    failed = r.quality_analysis(control, item(initial, worse), baseline, fixture, r.QUALITY_SHA)
    passed('point_and_upper_above_margin_fail_without_changing_original_compact', lambda: r.require(
        not failed['new_norm_primary_noninferiority_supported'], 'Quality margin relaxed'))
    for name, badcontrol, badcandidate, badbaseline in (
        ('control_score_reuse_drift', item(initial, changed), candidate, baseline),
        ('initial_scores_disagree', control, item(final, changed), baseline),
        ('retained_baseline_row_missing', control, candidate, baseline[:-1])):
        rejected(name, lambda a=badcontrol, b=badcandidate, c=badbaseline:
            r.quality_analysis(a, b, c, fixture, r.QUALITY_SHA))
    for name, edit in (
        ('missing_raw_quality_row', lambda x: x['per_rank'][0]['records'].pop()),
        ('nonfinite_raw_quality', lambda x: x['per_rank'][0]['records'][0].update(nll_sum=float('nan'))),
        ('quality_padding', lambda x: x['per_rank'][0]['records'][0].update(padding=True)),
        ('wrong_quality_target_mask', lambda x: x['per_rank'][0]['records'][0].update(target_tokens=2)),
        ('wrong_native_score_summary', lambda x: x['score'].update(nll=0.))):
        bad = copy.deepcopy(changed); edit(bad)
        rejected(name, lambda bad=bad: r.quality.quality_rows(bad, fixture, r.QUALITY_SHA))
    left, right = r.quality.aggregate(baseline)['per_repo'], r.quality.aggregate(raw(2.005)[0])['per_repo']
    passed('fixed_paired_repository_bootstrap_matches_independent_frozen_helper', lambda: r.require(
        r.quality.bootstrap(left, right) == r.stats.bootstrap(left, right, samples=10000, seed=7), 'Bootstrap arithmetic differs'))
    passed('fixed_no_refit_policy', lambda: r.require((r.quality.MARGIN, r.quality.DRAWS, r.quality.SEED) == (.01, 10000, 7), 'Refitted policy'))
    with tempfile.TemporaryDirectory(prefix='norm-SFT-reader-proof-') as temporary:
        directory = Path(temporary); worker = directory / 'worker'; worker.mkdir()
        expected = {f'adapter_{i}': [1] for i in range(100)}
        safefile(worker / 'adapters.full.safetensors', {name: ('BF16', [1], b'\x80\x3f') for name in expected})
        for rank in range(6):
            tensors, metadata = {}, {}
            for index, name in enumerate(expected):
                for label in ('parameter', 'step', 'exp_avg', 'exp_avg_sq'):
                    key = f'parameter_{index}' if label == 'parameter' else f'optimizer_{index}_{label}'
                    shape, dtype, payload = ([], 'F32', struct.pack('<f', 6.)) if label == 'step' else ([1], 'BF16', b'\x80\x3f')
                    tensors[key] = (dtype, shape, payload)
                    metadata[key] = {'parameter_name': name, 'global_shape': shape, 'local_shape': shape, 'distributed': False,
                        'dtype': 'torch.float32' if label == 'step' else 'torch.bfloat16', 'optimizer_key': label}
            safefile(worker / f'rank{rank}.training-state.safetensors', tensors)
            safefile(worker / f'rank{rank}.gradients.safetensors', {f'parameter_{i}': ('BF16', [1], b'\x80\x3f') for i in range(100)})
            (worker / f'rank{rank}.training-state.json').write_text(json.dumps({'format': 'sft_local_adapter_adam_state_v1',
                'rank': rank, 'world_size': 6, 'parameter_names': list(expected), 'full_adapter_file': 'adapters.full.safetensors', 'tensors': metadata}))
        passed('candidate_full100_adapters_all_six400Adam100gradient_payloads_finite_step6', lambda: r.state_inventory({'path': directory}, expected))
        file = worker / 'rank3.training-state.safetensors'; original = file.read_bytes()
        length = struct.unpack('<Q', original[:8])[0]; header = json.loads(original[8:8 + length])
        def altered(key, payload):
            start = 8 + length + header[key]['data_offsets'][0]
            file.write_bytes(original[:start] + payload + original[start + len(payload):])
        altered('parameter_0', b'\x81\x3f')
        rejected('local_final_adapter_not_scored_full_bytes', lambda: r.state_inventory({'path': directory}, expected))
        altered('optimizer_0_step', struct.pack('<f', 3.))
        rejected('candidate_Adam_step_not6', lambda: r.state_inventory({'path': directory}, expected))
        altered('optimizer_0_exp_avg', b'\x80\x7f')
        rejected('candidate_nonfinite_Adam_moment', lambda: r.state_inventory({'path': directory}, expected))
        altered('optimizer_0_exp_avg', b'\x81\x3f')
        passed('finite_candidate_changed_Adam_bytes_not_crossarm_gate', lambda: r.state_inventory({'path': directory}, expected))
        file.write_bytes(original)
        entry = HERE / 'e2b_fused_norm_sft_readout_resume_20261008.py'
        run = subprocess.run([sys.executable, str(entry), '--plan', '/nonexistent', '--output', str(directory / 'never.json')],
            check=True, capture_output=True, text=True, timeout=10)
        passed('defaultoff_no_plan_payload_or_output', lambda: r.require(json.loads(run.stdout)['payload_reads'] == 0
            and not (directory / 'never.json').exists(), 'Default-off crossed boundary'))
        held = directory / 'held.json'; held.write_text(json.dumps({'schema': 'e2b_fused_norm_SFT_readout_preparation_v1', 'dispatch_admitted': False}))
        run = subprocess.run([sys.executable, str(entry), '--run', '--plan', str(held), '--output', str(directory / 'never.json')],
            capture_output=True, text=True, timeout=10)
        passed('unadmitted_CPU_run_rejects_before_new_jobs', lambda: r.require(run.returncode != 0
            and not (directory / 'never.json').exists() and 'CPU readout not admitted' in run.stderr, 'Unadmitted CPU readout accepted'))
    parsed = ast.parse((HERE / 'e2b_fused_norm_sft_readout_resume_20261008.py').read_text())
    passed('reader_source_no_framework_imports', lambda: r.require(not any(
        (isinstance(node, ast.Import) and any(alias.name.split('.')[0] in ('torch', 'numpy', 'safetensors') for alias in node.names))
        or (isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] in ('torch', 'numpy', 'safetensors'))
        for node in ast.walk(parsed)), 'Framework import exists'))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    r.require(peak <= 2 * 1024**3 and time.monotonic() - began < 110 and 'torch' not in sys.modules and 'numpy' not in sys.modules, 'Proof resource/framework bound')
    report = {'schema': 'e2b_fused_norm_SFT_readout_CPU_proof_v1', 'status': 'PASS', 'checks': checks, 'check_count': len(checks),
        'reader_sha256': r.stats.sha(HERE / 'e2b_fused_norm_sft_readout_resume_20261008.py'), 'proof_source_sha256': r.stats.sha(Path(__file__)),
        'actual_NEW_pilot_outputs_losses_quality_states_metrics_read': False, 'framework_imports': [], 'GPU_calls': 0,
        'CPU_resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': peak, 'RAM_cap_GiB': 2},
        'limits': 'Synthetic new norm routes, protected admission, complete component contract, fixed population policy and tiny stdlib state fixtures. Frozen previous full training/receipt/ROI parser proof is reused; no new experiment assessment.'}
    with OUTPUT.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': 'PASS', 'check_count': len(checks), 'sha256': r.stats.sha(OUTPUT), 'CPU_resources': report['CPU_resources']}))


if __name__ == '__main__':
    main()
