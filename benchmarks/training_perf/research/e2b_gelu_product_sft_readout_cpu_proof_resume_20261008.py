"""Synthetic exact GELUProduct reader proof; reads source contracts, no pilot outcomes."""
import ast
import copy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import e2b_gelu_product_sft_readout_resume_20261008 as adapter
from types import SimpleNamespace
reader = SimpleNamespace(**adapter.prepared())

HERE = Path(__file__).resolve().parent


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {36, 37})
    output = HERE / 'e2b-gelu-product-sft-readout-resume-20261008-cpu-proof-v1.json'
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
    builder = HERE / 'e2b-compact-pointer-sft-readout-resume-20261008-cpu-proof-v1.py'
    tree = ast.parse(builder.read_text())
    boundary = next(i for i, node in enumerate(tree.body) if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'passed')
    namespace = {'__file__': str(builder)}
    exec(compile(ast.Module(body=tree.body[:boundary], type_ignores=[]), 'frozen-synthetic-builder-prefix', 'exec'), namespace)
    reference = copy.deepcopy(namespace['item'])
    for rank in reference['result']['per_rank']:
        for row in rank['rows']:
            row['useful_linear_head_lora_ple_flops'] = 10**12
            row['algorithmic_attention_forward_and_backward_flops_estimate'] = row['useful_model_training_flops_estimate'] - 10**12
    plans, items, runtime, prespec = {}, {}, {}, {'jobs': {}, 'manifests': {}, 'preparations': {},
        'admitted_plans': {}, 'admitted_plan_sha256': {}, 'admitted_metadata': {}, 'admitted_hold_reason': {},
        'component_timing_contract': {'schema': 'e2b_gelu_product_timing_readout_v1',
            'status': 'CONTROLLED_COMPONENT_TIMING_ADMITTED',
            'required_flags': ['all_raw_event_and_wall_summaries_recomputed',
                'both_architectures_complete_API_gain_gate_pass', 'eligible_for_short_training_regression'],
            'bindings': {'capture_admission_sha256': '9f5fd8e6b09130d0a67eb7dc14cd76768d216b1bf0334eade52d13fb5fa1944a',
                'fixture_sha256': '22fb1b2c5816ba0e9c47c86ce8a70ee84eb19c1db317e1aa1bbb7659a31defbc'}}}
    original_read, original_archive, original_pinned = reader.stats.read, reader.joint.archived, reader.quality.pinned
    contracts = {}; digests = {}
    for arm in ('native', 'fused'):
        plan_path = HERE / f'e2b-gelu-product-sft-resume-20261008-{arm}-admitted-plan-v2.json'
        preparation_path = HERE / f'e2b-gelu-product-sft-resume-20261008-{arm}-preparation-v1.json'
        manifest_path = HERE / f'e2b-gelu-product-sft-resume-20261008-{arm}-manifest-v2.json'
        preparation = original_read(preparation_path)
        plan = copy.deepcopy(preparation)
        plan.update(dispatch_admitted=True, default_off=False, hold_reason=None,
            root_independent_source_review='/synthetic/root-GELU-source-review.json',
            root_independent_source_review_sha256='c'*64)
        plan['source_sha256']['/synthetic/root-GELU-source-review.json'] = 'c'*64
        digests[arm] = ('a' if arm == 'native' else 'b') * 64
        manifest = original_read(HERE / f'e2b-gelu-product-sft-resume-20261008-{arm}-manifest-preparation-v1.json')
        manifest.update(dispatch_allowed=True,
            source_sha256=dict(plan['source_sha256'], **{str(plan_path): digests[arm]}))
        contracts[str(manifest_path)] = (copy.deepcopy(manifest), ('d' if arm == 'native' else 'e') * 64)
        plans[arm] = plan; path = Path('/synthetic') / manifest['label']
        item = copy.deepcopy(reference); item.update(path=path, job=manifest, quality=None)
        command = [value.replace('{output}', str(path / 'worker')) for value in manifest['command']]
        item['launch'] = {'gpus': list(range(6)), 'source_sha256': manifest['source_sha256'], 'command': command,
            'cores': list(range(26)), 'environment': {'CUDA_VISIBLE_DEVICES': ','.join(plan['uuids'])}, 'uuids': plan['uuids']}
        item['receipt'] = {'exit_code': 0, 'reason': 'completed', 'timed_out': False, 'label': manifest['label'],
            'gpus': list(range(6)), 'wall_seconds': 30., 'command': command}
        items[arm] = item; prespec['jobs'][arm] = str(path)
        prespec['manifests'][arm] = {'path': str(manifest_path), 'sha256': contracts[str(manifest_path)][1]}
        prespec['preparations'][arm] = {'path': str(preparation_path), 'sha256': reader.stats.sha(preparation_path)}
        prespec['admitted_plans'][arm] = str(plan_path); prespec['admitted_plan_sha256'][arm] = digests[arm]
        prespec['admitted_hold_reason'][arm] = plan['hold_reason']
        prespec['admitted_metadata'][arm] = {key: copy.deepcopy(plan[key]) for key in set(plan) - set(preparation)}
        for field in ('component_timing_admission', 'operation_admission', 'local_vjp_operation_plan'):
            prespec[field] = plan[field]
        prespec['fixture_sha256'] = '22fb1b2c5816ba0e9c47c86ce8a70ee84eb19c1db317e1aa1bbb7659a31defbc'
        digest = digests[arm]; argv = reader.joint.original_arguments(item, plan)
        for rank in range(6):
            active = rank in (2, 3, 4); tokens = {row['input_tokens'] for row in item['result']['per_rank'][rank]['rows']}
            runtime[str(path / f'worker/gelu-product-runtime-rank{rank}.json')] = {
                'schema': 'e2b_gelu_product_SFT_runtime_v1', 'rank': rank, 'gelu_arm': arm, 'completed': True,
                'candidate_active': arm == 'fused', 'plan_sha256': digest, 'entry_sha256': reader.ENTRY_SHA,
                'kernel_sha256': plan['source_sha256'][plan['gelu_kernel']], 'original_MLP_method_restored': True,
                'original_selected_norm_delegations': 1, 'original_SFT_source_forks': 0,
                'backward_arithmetic_native': True, 'automatic_promotion': False,
                'calls': {'forward_6144': 210, 'forward_12288': 140} if arm == 'fused' else {}}
            norm_calls = {'native_unsupported': 1, **{'forward_' + kind: 1 for kind in
                ('1536_scale1', '256_scale1', '512_scale1', '256_scale0')},
                'backward_1536_scale1': 1232, 'backward_512_scale1': 70,
                'backward_256_scale1': 287, 'backward_256_scale0': 84}
            runtime[str(path / f'worker/fused-norm-runtime-rank{rank}.json')] = {
                'schema': 'e2b_fused_norm_SFT_runtime_v1', 'rank': rank, 'completed': True, 'norm_arm': 'fused',
                'plan_sha256': digest, 'entry_sha256': reader.norm.ENTRY_SHA,
                'kernel_sha256': plan['source_sha256'][plan['norm_kernel']], 'candidate_active': True,
                'original_norm_method_restored': True, 'original_composition_delegations': 1, 'original_SFT_source_forks': 0,
                'heldout_no_grad_uses_original_norm': True, 'unscaled512_uses_original_norm': True,
                'automatic_promotion': False, 'calls': norm_calls}
            runtime[str(path / f'worker/pointer-product-runtime-rank{rank}.json')] = {
                'rank': rank, 'arm': 'pointer', 'completed': True, 'plan_sha256': digest, 'actual_original_SFT_argv': argv,
                'QK_calls': 28*14 if active else 0, 'dP_calls': 28*7 if active else 0,
                'live_layouts': [{'operation': op, 'tokens': t, 'operand_stride': [256, 2048, 1]}
                    for op in ('QK', 'dP') for t in tokens] if active else []}
            runtime[str(path / f'worker/compact-runtime-rank{rank}.json')] = {
                'rank': rank, 'arm': 'compact', 'completed': True, 'plan_sha256': digest,
                'actual_original_SFT_argv': argv, 'backward_calls': 28*7 if active else 0,
                'live_layouts': [{'tokens': t, 'query_stride': [8*t*256, 256, 2048, 1],
                    'incoming_stride': [8*t*256, 2048, 256, 1]} for t in tokens] if active else []}
            runtime[str(path / f'worker/compact-pointer-runtime-rank{rank}.json')] = {
                'schema': 'e2b_compact_pointer_composition_runtime_v1', 'rank': rank, 'arm': 'compact', 'completed': True,
                'plan_sha256': digest, 'entry_source_sha256': reader.joint.ENTRY_SHA, 'original_SFT_delegations': 1,
                'original_SFT_source_forks': 0, 'pointer_products_enabled_in_both_arms': True,
                'compact_backward_enabled': True, 'automatic_promotion': False}
    component = copy.deepcopy(original_read(HERE / 'e2b-gelu-product-timing-resume-20261008-readout-result-v1.json'))
    operation_plan = original_read(HERE / 'e2b-gelu-product-autograd-resume-20261008-admitted-plan-v2.json')
    operation = {'schema': 'e2b_gelu_product_autograd_independent_readout_v1',
        'status': 'FULL_FIRST_ORDER_LOCAL_VJP_BYTES_EXACT_RETAINED_CASES',
        'all_required_operation_checks_pass': True, 'both_architectures_all_required_gates_pass': True,
        'first_order_autograd_qualified_for_declared_cases_only': True,
        'higher_order_autograd_qualified': False, 'actual_wide_model_inputs_captured': False,
        'performance_qualified': False, 'training_quality_qualified': False, 'automatic_promotion': False,
        'evidence': {'operation_plan_sha256': prespec['local_vjp_operation_plan']['sha256']},
        'stages': [{'physical_GPU': gpu, 'case': label, 'shape': list(shape),
            'native_candidate_full_bytes': {'Z': True, 'gG': True, 'gU': True}, 'all_ten_outputs_finite': True}
            for gpu in (1, 4) for label, shape in (
                ('captured_narrow', (1,7892,6144)), ('retained_prefix_narrow', (1,1024,6144)),
                ('duplicated_prefix_wide', (1,1024,12288)))]}
    def archived(item, path):
        arm = 'fused' if item['path'].name == items['fused']['path'].name else 'native'
        plan = plans[arm]
        if path == prespec['admitted_plans'][arm]:
            return plan, prespec['admitted_plan_sha256'][arm]
        if path == plan['component_timing_admission']['path']:
            return component, plan['component_timing_admission']['sha256']
        if path == plan['operation_admission']['path']:
            return operation, plan['operation_admission']['sha256']
        if path == plan['local_vjp_operation_plan']['path']:
            return operation_plan, plan['local_vjp_operation_plan']['sha256']
        if path == plan.get('root_independent_source_review'):
            return {}, plan['root_independent_source_review_sha256']
        if path == reader.argument(plan['sft_arguments'], 'inputs'):
            return namespace['fixture'], plan['source_sha256'][path]
        if path == str(reader.ROOT / 'models/gemma-4-E2B-it/config.json'):
            return namespace['config'], plan['source_sha256'][path]
        raise KeyError(path)
    reader.stats.read = lambda path: copy.deepcopy(runtime[str(path)]) if str(path) in runtime else original_read(path)
    reader.joint.archived = archived
    def pinned(path, digest):
        if path in contracts:
            value, wanted = contracts[path]
            reader.require(digest == wanted, 'Synthetic manifest pin changed')
            return copy.deepcopy(value)
        return original_pinned(path, digest)
    reader.quality.pinned = pinned
    try:
        for arm in ('native', 'fused'):
            passed('complete_' + arm + '_source_contract_and_synthetic_archive_admit', lambda arm=arm: reader.admit(items[arm], arm, prespec))
            passed('all42_exact_loss_gradient_rows_same_useful_work_' + arm, lambda arm=arm: reader.exact.exact_trajectory(reference, items[arm], 'native'))
        for name, mutate in (
            ('loss_update6', lambda x: x['result']['per_rank'][0]['rows'][6].update(global_loss_contribution=.501)),
            ('full_gradient_hash_update6', lambda x: x['result']['per_rank'][5]['rows'][6].update(gradient_sha256='f'*64)),
            ('changed_linear_work', lambda x: x['result']['per_rank'][1]['rows'][2].update(useful_linear_head_lora_ple_flops=1)),
            ('removed_work_like_embedding_arm', lambda x: x['result']['measured_loop'].update(useful_model_training_flops_estimate_total=2520277195309056))):
            bad = copy.deepcopy(items['fused']); mutate(bad)
            action = (lambda: reader.joint.verify_training(bad, plans['fused'])) if name == 'removed_work_like_embedding_arm' else (lambda: reader.exact.exact_trajectory(reference, bad, 'native'))
            rejected(name, action)
        key = str(items['fused']['path'] / 'worker/gelu-product-runtime-rank2.json')
        for name, mutate in (
            ('missing_wide_forward', lambda x: x['calls'].update(forward_12288=139)),
            ('hidden_native_fallback', lambda x: x['calls'].update(native_unsupported=1)),
            ('changed_native_backward', lambda x: x.update(backward_arithmetic_native=False)),
            ('unrestored_MLP', lambda x: x.update(original_MLP_method_restored=False))):
            original = copy.deepcopy(runtime[key]); mutate(runtime[key])
            rejected(name, lambda: reader.admit(items['fused'], 'fused', prespec)); runtime[key] = original
        normkey = str(items['fused']['path'] / 'worker/fused-norm-runtime-rank2.json')
        runtime[normkey]['calls']['backward_256_scale1'] -= 1
        rejected('unchanged239_norm_VJPs_perpass', lambda: reader.admit(items['fused'], 'fused', prespec))
        runtime[normkey]['calls']['backward_256_scale1'] += 1
        component['both_architectures_complete_API_gain_gate_pass'] = False
        rejected('component_timing_ineligible', lambda: reader.admit(items['fused'], 'fused', prespec))
        component['both_architectures_complete_API_gain_gate_pass'] = True
        operation['first_order_autograd_qualified_for_declared_cases_only'] = False
        rejected('independent_local_VJP_ineligible', lambda: reader.admit(items['fused'], 'fused', prespec))
        operation['first_order_autograd_qualified_for_declared_cases_only'] = True
        operation['stages'].pop()
        rejected('missing_other_architecture_case', lambda: reader.admit(items['fused'], 'fused', prespec))
        operation['stages'].append({'physical_GPU': 4, 'case': 'duplicated_prefix_wide', 'shape': [1,1024,12288],
            'native_candidate_full_bytes': {'Z': True, 'gG': True, 'gU': True}, 'all_ten_outputs_finite': True})
        operation_plan['source_sha256'][plans['fused']['gelu_kernel']] = 'f'*64
        rejected('changed_autograd_wrapper_source', lambda: reader.admit(items['fused'], 'fused', prespec))
        operation_plan['source_sha256'][plans['fused']['gelu_kernel']] = plans['fused']['source_sha256'][plans['fused']['gelu_kernel']]
        component['autograd_qualified'] = True
        rejected('forward_timing_claims_autograd', lambda: reader.admit(items['fused'], 'fused', prespec))
        component['autograd_qualified'] = False
        plans['fused']['new_arithmetic_scope'] = True
        rejected('undeclared_root_field', lambda: reader.admit(items['fused'], 'fused', prespec))
        del plans['fused']['new_arithmetic_scope']
    finally:
        reader.stats.read, reader.joint.archived, reader.quality.pinned = original_read, original_archive, original_pinned
    old = ast.parse(adapter.SOURCE.read_text()); new = ast.parse(adapter.prepared_source())
    old_functions = {node.name: node for node in old.body if isinstance(node, ast.FunctionDef)}
    new_functions = {node.name: node for node in new.body if isinstance(node, ast.FunctionDef)}
    passed('original_fullstate_helper_and_exacttrajectory_identity', lambda: reader.require(
        reader.joint.verify_states is adapter.basis.joint.verify_states
        and reader.exact.exact_trajectory is adapter.basis.exact.exact_trajectory,
        'Frozen state/trajectory helpers changed'))
    passed('original_analyze_AST_only_declared_arms_schema_seams', lambda: reader.require(
        ast.dump(new_functions['analyze'], include_attributes=False) == ast.dump(ast.parse(
            ast.get_source_segment(adapter.SOURCE.read_text(), old_functions['analyze'])
            .replace("'paired'", "'fused'")
            .replace('e2b_paired_mul_exact_SFT_readout_v1', 'e2b_gelu_product_exact_SFT_readout_v1')
            .replace('PairedMul', 'GELU/product')).body[0], include_attributes=False),
        'Original fullstate/performance/quality analysis changed'))
    with tempfile.TemporaryDirectory(prefix='gelu-product-reader-off-') as temporary:
        destination = Path(temporary) / 'never'
        child = subprocess.run([sys.executable, str(HERE / 'e2b_gelu_product_sft_readout_resume_20261008.py'),
            '--plan', '/does-not-exist', '--output', str(destination)], capture_output=True, text=True, check=True, timeout=10)
        passed('defaultoff_zero_payload_framework_GPU_output', lambda: reader.require(
            json.loads(child.stdout)['payload_reads'] == 0 and not destination.exists(), 'Defaultoff failed'))
    passed('stdlib_only_no_Torch_NumPy', lambda: reader.require('torch' not in sys.modules and 'numpy' not in sys.modules, 'Framework import'))
    report = {'schema': 'e2b_gelu_product_SFT_readout_CPU_proof_v1', 'status': 'PASS', 'checks': checks, 'check_count': len(checks),
        'reader_sha256': reader.stats.sha(Path(reader.__file__)), 'proof_source_sha256': reader.stats.sha(Path(__file__)),
        'builder_sha256': reader.stats.sha(builder), 'actual_new_SFT_results_states_metrics_losses_quality_read': False,
        'CPU_resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic()-began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, 'framework_imports': [], 'GPU_calls': 0},
        'basis_reader_sha256': adapter.SOURCE_SHA, 'actual_future_training_payload_reads': False,
        'limits': 'Synthetic archived source/fixture/runtime; real state streaming/exact parser remains frozen joint helper. No new actual SFT outcome or full tensor payload read.'}
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': 'PASS', 'check_count': len(checks), 'sha256': reader.stats.sha(output), 'CPU_resources': report['CPU_resources']}))


if __name__ == '__main__':
    main()
