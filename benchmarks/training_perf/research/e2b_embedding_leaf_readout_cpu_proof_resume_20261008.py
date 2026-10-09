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

import e2b_embedding_leaf_readout_resume_20261008 as reader

HERE = Path(__file__).resolve().parent


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {46, 47})
    output = HERE / 'e2b-embedding-leaf-readout-resume-20261008-cpu-proof-v1.json'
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
    source = (HERE.parent / 'sft.py').read_text(); tree = ast.parse(source)
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == 'saved_gradients' for target in node.targets))
    gating = [node for node in ast.walk(tree) if isinstance(node, ast.If) and assignment in list(ast.walk(node))
        and ast.dump(node.test) == ast.dump(ast.parse('repetition == 1', mode='eval').body)]
    passed('retained_gradient_array_scope_is_UPDATE1_not_final', lambda: reader.require(len(gating) == 1, 'Original gradient export scope changed'))
    with tempfile.TemporaryDirectory(prefix='embedding-leaf-reader-off-') as temporary:
        output_path = Path(temporary) / 'never'
        script = HERE / 'e2b_embedding_leaf_readout_resume_20261008.py'
        child = subprocess.run([sys.executable, str(script), '--plan', '/does-not-exist', '--output', str(output_path)], capture_output=True, text=True, check=True, timeout=10)
        passed('defaultoff_no_job_payload_output_or_framework', lambda: reader.require(json.loads(child.stdout)['payload_reads'] == 0 and not output_path.exists(), 'Default-off failed'))
        plan_path = Path(temporary) / 'held.json'; plan_path.write_text(json.dumps({'dispatch_admitted': False}))
        child = subprocess.run([sys.executable, str(script), '--run', '--plan', str(plan_path), '--output', str(output_path)], capture_output=True, text=True, timeout=10)
        passed('unadmitted_run_rejects_before_future_jobs', lambda: reader.require(child.returncode != 0 and 'Leaf CPU readout not admitted' in child.stderr and not output_path.exists(), 'Unadmitted reader ran'))
    passed('stdlib_only_no_Torch_NumPy', lambda: reader.require('torch' not in sys.modules and 'numpy' not in sys.modules, 'Framework import'))
    report = {'schema': 'e2b_embedding_leaf_readout_CPU_proof_v1', 'status': 'PASS', 'checks': checks, 'check_count': len(checks),
        'reader_sha256': stats_sha(HERE / 'e2b_embedding_leaf_readout_resume_20261008.py'), 'proof_source_sha256': stats_sha(Path(__file__)),
        'builder_sha256': stats_sha(builder), 'actual_future_pilot_results_metrics_states_quality_read': False,
        'CPU_resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, 'framework_imports': [], 'GPU_calls': 0},
        'limits': 'Full state streaming/exact comparison reuses unchanged frozen joint reader/parser proof; new semantic proof covers exact trajectory, precise changed ledger, guarded runtime and corrected update1 export scope.'}
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': 'PASS', 'check_count': len(checks), 'sha256': stats_sha(output), 'CPU_resources': report['CPU_resources']}))


def stats_sha(path):
    return reader.stats.sha(path)


if __name__ == '__main__':
    main()
