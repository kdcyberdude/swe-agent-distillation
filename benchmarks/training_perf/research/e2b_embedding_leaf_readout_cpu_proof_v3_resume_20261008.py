"""Synthetic source/ledger/trajectory/witness proof; never reads future outcomes."""
import ast
from collections import Counter
import copy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import e2b_embedding_leaf_readout_v3_resume_20261008 as reader

HERE = Path(__file__).resolve().parent


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {46, 47})
    output = HERE / 'e2b-embedding-leaf-readout-resume-20261008-cpu-proof-v3.json'
    if output.exists():
        raise ValueError('Create-only proof')
    checks = []
    def passed(name, action):
        action(); checks.append({'name': name, 'pass': True})
    def rejected(name, action):
        try:
            action()
        except (ValueError, KeyError, IndexError, TypeError):
            checks.append({'name': name, 'pass': True}); return
        raise AssertionError('Invalid synthetic fixture accepted: ' + name)
    # Reuse only the already frozen synthetic builder before its first test.
    # It constructs a fake six-update job and patches archive reads to fake
    # input/config data. No actual old/new job results or large tensors are read.
    builder = HERE / 'e2b-compact-pointer-sft-readout-resume-20261008-cpu-proof-v1.py'
    tree = ast.parse(builder.read_text())
    boundary = next(index for index, node in enumerate(tree.body) if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'passed')
    namespace = {'__file__': str(builder)}
    original_read, original_archive = reader.stats.read, reader.joint.archived
    try:
        exec(compile(ast.Module(body=tree.body[:boundary], type_ignores=[]), 'frozen-synthetic-builder-prefix', 'exec'), namespace)
        fake_joint = namespace['r']
        item, plan = namespace['item'], namespace['plan']
        # The builder loads the joint helper under a distinct module name.
        reader.joint.archived = namespace['archive']
        for rank in item['result']['per_rank']:
            for row in rank['rows']:
                row['useful_linear_head_lora_ple_flops'] = 10**12
                row['algorithmic_attention_forward_and_backward_flops_estimate'] = row['useful_model_training_flops_estimate'] - 10**12
        native = copy.deepcopy(item); pruned = copy.deepcopy(item)
        for rank in pruned['result']['per_rank']:
            for row in rank['rows']:
                deleted = reader.DELETED_PER_TOKEN * row['input_tokens']
                row['useful_model_training_flops_estimate'] -= deleted
                row['useful_linear_head_lora_ple_flops'] -= deleted
        for aggregate in pruned['result']['aggregate']:
            aggregate['useful_model_training_flops_estimate'] -= reader.DELETED_PER_TOKEN * aggregate['input_tokens']
        work = reader.ORIGINAL_WORK - reader.DELETED_PER_TOKEN * 274440
        loop = pruned['result']['measured_loop']
        loop['useful_model_training_flops_estimate_total'] = work
        loop['estimated_useful_tflops'] = work / loop['seconds'] / 1e12
        loop['estimated_mfu_pct_of_nominal_dense_bf16'] = work / loop['seconds'] / (1124.1e12) * 100
        passed('original_full_protocol_helper_unchanged_native', lambda: reader.verify_training(native, plan, 'native'))
        passed('full_protocol_helper_pruned_only_one_exact_work_constant_changed', lambda: reader.verify_training(pruned, plan, 'pruned'))
        passed('exact42_loss_gradient_rows_and6aggregates_with_precise_linear_deletion', lambda: reader.exact_trajectory(native, pruned, 'pruned'))
        passed('native_zero_work_deletion_exact', lambda: reader.exact_trajectory(native, native, 'native'))
        passed('ledger_derivation_fixed_first_local_layer_and_PLE', lambda: reader.require(
            reader.DELETED_PER_TOKEN == 35586048 and work == 2520277195309056, 'Ledger derivation changed'))
        for name, edit, action in (
            ('wrong_total_useful_work', lambda x: x['result']['measured_loop'].update(useful_model_training_flops_estimate_total=reader.ORIGINAL_WORK),
                lambda x: reader.verify_training(x, plan, 'pruned')),
            ('wrong_useful_MFU_denominator', lambda x: x['result']['measured_loop'].update(estimated_mfu_pct_of_nominal_dense_bf16=native['result']['measured_loop']['estimated_mfu_pct_of_nominal_dense_bf16']),
                lambda x: reader.verify_training(x, plan, 'pruned')),
            ('update6_gradient_hash_drift', lambda x: x['result']['per_rank'][4]['rows'][6].update(gradient_sha256='f'*64),
                lambda x: reader.exact_trajectory(native, x, 'pruned')),
            ('warmup_loss_drift', lambda x: x['result']['per_rank'][0]['rows'][0].update(global_loss_contribution=.5001),
                lambda x: reader.exact_trajectory(native, x, 'pruned')),
            ('deleted_attention_ledger_instead_of_input_VJP', lambda x: x['result']['per_rank'][2]['rows'][3].update(algorithmic_attention_forward_and_backward_flops_estimate=0),
                lambda x: reader.exact_trajectory(native, x, 'pruned')),
            ('wrong_linear_deletion', lambda x: x['result']['per_rank'][3]['rows'][2].update(useful_linear_head_lora_ple_flops=0),
                lambda x: reader.exact_trajectory(native, x, 'pruned')),
            ('aggregate_loss_drift', lambda x: x['result']['aggregate'][5].update(loss=3.1),
                lambda x: reader.exact_trajectory(native, x, 'pruned')),
            ('wrong_original_target_mask', lambda x: x['result']['per_rank'][1]['rows'][3].update(target_tokens=0),
                lambda x: reader.verify_training(x, plan, 'pruned')),
            ('wrong_covering_loop_seconds', lambda x: x['result']['measured_loop'].update(seconds=9.),
                lambda x: reader.verify_training(x, plan, 'pruned')),
            ('wrong_six_board_energy', lambda x: x['result']['measured_loop'].update(joules=500.),
                lambda x: reader.verify_training(x, plan, 'pruned'))):
            bad = copy.deepcopy(pruned); edit(bad); rejected(name, lambda bad=bad, action=action: action(bad))
        rows = [rank['rows'] for rank in item['result']['per_rank']]
    finally:
        reader.stats.read = original_read
        reader.joint.archived = original_archive
        if 'fake_joint' in locals():
            fake_joint.stats.read = original_read
            fake_joint.archived = original_archive
    def witnesses(arm):
        values = []
        for rank in range(6):
            values.append({'schema': 'e2b_embedding_leaf_SFT_runtime_v1', 'rank': rank, 'leaf_arm': arm,
                'completed': True, 'plan_sha256': 'p', 'entry_sha256': reader.ENTRY_SHA, 'original_methods_restored': True,
                'original_SFT_source_forks': 0, 'original_selected_norm_delegations': 1, 'automatic_promotion': False,
                'existing_or_original_input_gradient_hooks_removed': 0, 'observer_hooks_removed': 1,
                'tensor_clones': 0, 'tensor_references_retained_by_observer': 0, 'pending_checkpoint_contexts': 0,
                'calls': {'enable_calls': 1, 'scope_eligible': 1, 'verified_nonreentrant_checkpoint_calls': 1,
                    'verified_checkpointed_modules': 36, 'suppressed_enable_calls' if arm == 'pruned' else 'original_enable_calls': 1},
                'embedding_outputs': [{'grad_enabled': True, 'requires_grad': arm == 'native', 'is_leaf': True,
                    'dtype': 'torch.bfloat16', 'shape': [1, tokens, 1536], 'stride': [tokens*1536, 1536, 1], 'calls': count}
                    for tokens, count in Counter(row['input_tokens'] for row in rows[rank]).items()]})
        return values
    for arm in ('native', 'pruned'):
        passed('all_six_' + arm + '_exact_factory_checkpoint_embedding_witnesses', lambda arm=arm:
            reader.leaf_witnesses(witnesses(arm), arm, {}, 'p', rows))
    for name, edit in (
        ('missing_rank', lambda x: x.pop()), ('unknown_parent_hook_scope', lambda x: x[0]['calls'].update(scope_preexisting_embedding_forward_hook=1)),
        ('wrong_checkpoint_module_count', lambda x: x[1]['calls'].update(verified_checkpointed_modules=35)),
        ('candidate_still_forces_embedding_gradient', lambda x: x[2]['embedding_outputs'][0].update(requires_grad=True)),
        ('embedding_forward_replayed_or_scored', lambda x: x[3]['embedding_outputs'][0].update(calls=8)),
        ('existing_hook_removed', lambda x: x[4].update(existing_or_original_input_gradient_hooks_removed=1)),
        ('unrestored_methods', lambda x: x[5].update(original_methods_restored=False)),
        ('observer_retained_tensor', lambda x: x[2].update(tensor_references_retained_by_observer=1)),
        ('changed_embedding_layout', lambda x: x[1]['embedding_outputs'][0].update(stride=[1, 1, 1]))):
        bad = witnesses('pruned'); edit(bad)
        rejected(name, lambda bad=bad: reader.leaf_witnesses(bad, 'pruned', {}, 'p', rows))
    complete_admission(native, pruned, rows, witnesses, passed, rejected)
    source = (HERE.parent / 'sft.py').read_text(); tree = ast.parse(source)
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == 'saved_gradients' for target in node.targets))
    gating = [node for node in ast.walk(tree) if isinstance(node, ast.If) and assignment in list(ast.walk(node))
        and ast.dump(node.test) == ast.dump(ast.parse('repetition == 1', mode='eval').body)]
    passed('retained_gradient_array_scope_is_UPDATE1_not_final', lambda: reader.require(len(gating) == 1, 'Original gradient export scope changed'))
    with tempfile.TemporaryDirectory(prefix='embedding-leaf-reader-off-') as temporary:
        output_path = Path(temporary) / 'never'
        script = HERE / 'e2b_embedding_leaf_readout_v3_resume_20261008.py'
        child = subprocess.run([sys.executable, str(script), '--plan', '/does-not-exist', '--output', str(output_path)], capture_output=True, text=True, check=True, timeout=10)
        passed('defaultoff_no_job_payload_output_or_framework', lambda: reader.require(json.loads(child.stdout)['payload_reads'] == 0 and not output_path.exists(), 'Default-off failed'))
        plan_path = Path(temporary) / 'held.json'; plan_path.write_text(json.dumps({'dispatch_admitted': False}))
        child = subprocess.run([sys.executable, str(script), '--run', '--plan', str(plan_path), '--output', str(output_path)], capture_output=True, text=True, timeout=10)
        passed('unadmitted_run_rejects_before_future_jobs', lambda: reader.require(child.returncode != 0 and 'Leaf CPU readout not admitted' in child.stderr and not output_path.exists(), 'Unadmitted reader ran'))
    passed('stdlib_only_no_Torch_NumPy', lambda: reader.require('torch' not in sys.modules and 'numpy' not in sys.modules, 'Framework import'))
    report = {'schema': 'e2b_embedding_leaf_readout_CPU_proof_v3', 'status': 'PASS', 'checks': checks, 'check_count': len(checks),
        'reader_sha256': stats_sha(HERE / 'e2b_embedding_leaf_readout_v3_resume_20261008.py'), 'proof_source_sha256': stats_sha(Path(__file__)),
        'builder_sha256': stats_sha(builder), 'actual_future_pilot_results_metrics_states_quality_read': False,
        'CPU_resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, 'framework_imports': [], 'GPU_calls': 0},
        'limits': 'Full state streaming/exact comparison reuses unchanged frozen joint reader/parser proof; new semantic proof covers exact trajectory, precise changed ledger, guarded runtime and corrected update1 export scope.'}
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': 'PASS', 'check_count': len(checks), 'sha256': stats_sha(output), 'CPU_resources': report['CPU_resources']}))


def stats_sha(path):
    return reader.stats.sha(path)


def complete_admission(native, pruned, rows, make_leaf_witnesses, passed, rejected):
    plans, items, runtime, prespec = {}, {}, {}, {
        'jobs': {}, 'manifests': {}, 'preparations': {}, 'admitted_plans': {}, 'admitted_plan_sha256': {}, 'root_metadata': {}}
    fixture = {'format': 'sft_varying_batches_v1', 'batches': []}
    for index in range(6):
        examples = [{'input_ids': [0] * row[index+1]['input_tokens'], 'target_tokens': row[index+1]['target_tokens'],
            'loss_start': row[index+1]['input_tokens'] - row[index+1]['target_tokens']} for row in rows]
        fixture['batches'].append({'examples': examples, 'global_input_tokens': sum(len(e['input_ids']) for e in examples),
            'global_target_tokens': sum(e['target_tokens'] for e in examples)})
    config_path = reader.ROOT / 'models/gemma-4-E2B-it/config.json'
    config = reader.stats.read(config_path)
    original_read, original_archive = reader.stats.read, reader.joint.archived
    for arm, base_item in (('native', native), ('pruned', pruned)):
        plan_path = HERE / f'e2b-embedding-leaf-resume-20261008-{arm}-admitted-plan-v4.json'
        preparation = HERE / f'e2b-embedding-leaf-resume-20261008-{arm}-preparation-v2.json'
        manifest_path = HERE / f'e2b-embedding-leaf-resume-20261008-{arm}-manifest-v4.json'
        plan, manifest = original_read(plan_path), original_read(manifest_path)
        plans[arm] = plan
        path = Path('/synthetic') / manifest['label']
        item = copy.deepcopy(base_item); item['path'] = path; item['job'] = manifest; item['quality'] = None
        command = [value.replace('{output}', str(path / 'worker')) for value in manifest['command']]
        item['launch'] = {'gpus': list(range(6)), 'source_sha256': manifest['source_sha256'], 'command': command,
            'cores': list(range(26)), 'environment': {'CUDA_VISIBLE_DEVICES': ','.join(plan['uuids'])}, 'uuids': plan['uuids']}
        item['receipt'] = {'exit_code': 0, 'reason': 'completed', 'timed_out': False, 'label': manifest['label'],
            'gpus': list(range(6)), 'wall_seconds': 30., 'command': command}
        items[arm] = item
        prespec['jobs'][arm] = str(path)
        prespec['manifests'][arm] = {'path': str(manifest_path), 'sha256': stats_sha(manifest_path)}
        prespec['preparations'][arm] = {'path': str(preparation), 'sha256': stats_sha(preparation)}
        prespec['admitted_plans'][arm] = str(plan_path); prespec['admitted_plan_sha256'][arm] = stats_sha(plan_path)
        prespec['root_metadata'][arm] = {key: copy.deepcopy(plan[key]) for key in
            ('root_independent_source_review', 'root_independent_source_review_sha256', 'gradient_payload_interpretation')}
        argv = reader.joint.original_arguments(item, plan); digest = stats_sha(plan_path)
        leaf = make_leaf_witnesses(arm)
        for value in leaf:
            value['plan_sha256'] = digest
        for rank in range(6):
            active = rank in (2, 3, 4); tokens = {row['input_tokens'] for row in rows[rank]}
            runtime[str(path / f'worker/embedding-leaf-runtime-rank{rank}.json')] = leaf[rank]
            runtime[str(path / f'worker/fused-norm-runtime-rank{rank}.json')] = {'rank': rank,
                'schema': 'e2b_fused_norm_SFT_runtime_v1', 'completed': True, 'norm_arm': 'fused', 'plan_sha256': digest,
                'entry_sha256': reader.norm.ENTRY_SHA, 'kernel_sha256': plan['source_sha256'][plan['norm_kernel']],
                'candidate_active': True, 'original_norm_method_restored': True, 'original_composition_delegations': 1,
                'original_SFT_source_forks': 0, 'heldout_no_grad_uses_original_norm': True, 'unscaled512_uses_original_norm': True,
                'automatic_promotion': False, 'calls': {'native_unsupported': 1, **{phase + '_' + kind: 1 for phase in
                    ('forward', 'backward') for kind in ('1536_scale1', '256_scale1', '512_scale1', '256_scale0')}}}
            runtime[str(path / f'worker/pointer-product-runtime-rank{rank}.json')] = {'rank': rank, 'arm': 'pointer',
                'completed': True, 'plan_sha256': digest, 'actual_original_SFT_argv': argv,
                'QK_calls': 28*14 if active else 0, 'dP_calls': 28*7 if active else 0,
                'live_layouts': [{'operation': operation, 'tokens': t, 'operand_stride': [256, 2048, 1]}
                    for operation in ('QK', 'dP') for t in tokens] if active else []}
            runtime[str(path / f'worker/compact-runtime-rank{rank}.json')] = {'rank': rank, 'arm': 'compact', 'completed': True,
                'plan_sha256': digest, 'actual_original_SFT_argv': argv, 'backward_calls': 28*7 if active else 0,
                'live_layouts': [{'tokens': t, 'query_stride': [8*t*256, 256, 2048, 1],
                    'incoming_stride': [8*t*256, 2048, 256, 1]} for t in tokens] if active else []}
            runtime[str(path / f'worker/compact-pointer-runtime-rank{rank}.json')] = {'schema': 'e2b_compact_pointer_composition_runtime_v1',
                'rank': rank, 'arm': 'compact', 'completed': True, 'plan_sha256': digest,
                'entry_source_sha256': reader.joint.ENTRY_SHA, 'original_SFT_delegations': 1, 'original_SFT_source_forks': 0,
                'pointer_products_enabled_in_both_arms': True, 'compact_backward_enabled': True, 'automatic_promotion': False}
    def archived(item, path):
        arm = 'pruned' if item['path'].name == items['pruned']['path'].name else 'native'
        plan = plans[arm]
        if path == prespec['admitted_plans'][arm]:
            return plan, prespec['admitted_plan_sha256'][arm]
        if path == plan['root_independent_source_review']:
            return {}, plan['root_independent_source_review_sha256']
        if path == reader.argument(plan['sft_arguments'], 'inputs'):
            return fixture, plan['source_sha256'][path]
        if path == str(config_path):
            return config, plan['source_sha256'][path]
        raise KeyError(path)
    reader.stats.read = lambda path: copy.deepcopy(runtime[str(path)]) if str(path) in runtime else original_read(path)
    reader.joint.archived = archived
    try:
        for arm in ('native', 'pruned'):
            passed('complete_' + arm + '_admit_real_v4_fields_fake_archive_runtime_ROI', lambda arm=arm: reader.admit(items[arm], arm, prespec))
        passed('actual_v4_manifest_omits_both_optional_queue_fields', lambda: reader.require(
            all('diagnostic_timing' not in item['job'] and 'environment' not in item['job'] for item in items.values()),
            'Synthetic admission failed to reproduce absent actual metadata'))
        for name, mutate in (
            ('result_diagnostic_true', lambda x: x['result'].update(diagnostic_timing=True)),
            ('result_profiled_update', lambda x: x['result'].update(profiled_repetition=1)),
            ('job_diagnostic_true', lambda x: x['job'].update(diagnostic_timing=True)),
            ('job_kind_diagnostic', lambda x: x['job'].update(kind='diagnostic')),
            ('command_profile_flag', lambda x: x['job']['command'].append('--profile')),
            ('command_profile_equals', lambda x: x['job']['command'].append('--profile=1')),
            ('nonempty_environment', lambda x: x['job'].update(environment={'NCCL_DEBUG':'INFO'}))):
            bad = copy.deepcopy(items['pruned']); mutate(bad)
            rejected('optional_default_guard_' + name, lambda bad=bad: reader.validate_receipt(bad))
        explicit = copy.deepcopy(items['pruned']); explicit['job'].update(diagnostic_timing=False, environment={})
        passed('same_explicit_nondiagnostic_empty_environment_receipt', lambda: reader.validate_receipt(explicit))
        for name, mutate in (
            ('changed_gradient_export_interpretation', lambda x: x['gradient_payload_interpretation'].update(saved_rank_gradient_payload_update=6)),
            ('changed_root_review_digest', lambda x: x.update(root_independent_source_review_sha256='f'*64)),
            ('undeclared_root_metadata_field', lambda x: x.update(root_arithmetic_override=True))):
            original = copy.deepcopy(plans['pruned']); mutate(plans['pruned'])
            rejected('complete_admit_' + name, lambda: reader.admit(items['pruned'], 'pruned', prespec))
            plans['pruned'] = original
        bad = copy.deepcopy(items['pruned']); bad['receipt']['wall_seconds'] = 91.
        rejected('complete_admit_90s_cap_preserved', lambda: reader.admit(bad, 'pruned', prespec))
        key = str(items['pruned']['path'] / 'worker/embedding-leaf-runtime-rank2.json')
        runtime[key]['entry_sha256'] = 'f'*64
        rejected('complete_admit_wrong_executed_leaf_source', lambda: reader.admit(items['pruned'], 'pruned', prespec))
    finally:
        reader.stats.read, reader.joint.archived = original_read, original_archive


if __name__ == '__main__':
    main()
