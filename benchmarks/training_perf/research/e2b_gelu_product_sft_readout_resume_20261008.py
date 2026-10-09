"""Default-off exact six-update GELU/product reader over frozen state helpers.

Forward timing and first-order local VJP evidence are separate prerequisites.
Actual full-width/current-norm training must reproduce the original reference.
"""
import ast
from pathlib import Path

import e2b_paired_mul_sft_readout_resume_20261008 as basis

HERE, require = basis.HERE, basis.require
SOURCE = HERE / 'e2b_paired_mul_sft_readout_resume_20261008.py'
SOURCE_SHA = 'fca04f3afde23d48b9b2a9d55dff49817d3c37d1385022ebd0ece4d46c474511'
ENTRY = str(HERE / 'e2b_gelu_product_sft_resume_20261008.py')
ENTRY_SHA = '1f2f1cb32e5c74cd19e0180ae490de4fe7572f0b3176389b5b84e0e153cb3488'


def gelu_witnesses(values, arm, plan, digest):
    require([value['rank'] for value in values] == list(range(6)), 'GELU six-rank coverage differs')
    for value in values:
        require(value['schema'] == 'e2b_gelu_product_SFT_runtime_v1' and value['gelu_arm'] == arm
            and value['completed'] is True and value['candidate_active'] is (arm == 'fused')
            and value['plan_sha256'] == digest and value['entry_sha256'] == ENTRY_SHA
            and value['kernel_sha256'] == plan['source_sha256'][plan['gelu_kernel']]
            and value['original_MLP_method_restored'] is True and value['original_selected_norm_delegations'] == 1
            and value['original_SFT_source_forks'] == 0 and value['backward_arithmetic_native'] is True
            and value['automatic_promotion'] is False, 'GELU original backward/source/restoration differs')
        calls = value['calls']
        if arm == 'native':
            require(calls == {}, 'Native control changed MLP arithmetic')
        else:
            require(set(calls) == {'forward_6144', 'forward_12288'}
                and all(type(count) is int for count in calls.values())
                and 15 * 7 <= calls['forward_6144'] <= 15 * 14
                and 20 * 7 <= calls['forward_12288'] <= 20 * 14,
                'Full narrow/wide original-or-single-replay forward coverage differs')


def prerequisites(item, plan, prespec):
    for field in ('component_timing_admission', 'operation_admission', 'local_vjp_operation_plan'):
        require(plan[field] == prespec[field], 'Prospective GELU prerequisite binding differs: ' + field)
        path, digest = plan[field]['path'], plan[field]['sha256']
        require(plan['source_sha256'].get(path) == digest, 'GELU prerequisite outside executed closure')
    timing, timing_sha = basis.joint.archived(item, plan['component_timing_admission']['path'])
    operation, operation_sha = basis.joint.archived(item, plan['operation_admission']['path'])
    operation_plan, operation_plan_sha = basis.joint.archived(item, plan['local_vjp_operation_plan']['path'])
    require(timing_sha == plan['component_timing_admission']['sha256']
        and operation_sha == plan['operation_admission']['sha256']
        and operation_plan_sha == plan['local_vjp_operation_plan']['sha256'], 'Archived GELU prerequisites differ')
    require(timing['schema'] == 'e2b_gelu_product_complete_timing_readout_v1'
        and timing['status'] == 'CONTROLLED_COMPONENT_TIMING_ADMITTED'
        and timing['both_architectures_complete_API_gain_gate_pass'] is True
        and timing['raw_event_and_wall_summaries_independently_recomputed'] is True
        and timing['kernel_sha256'] == plan['source_sha256'][plan['gelu_forward_kernel']]
        and timing['fixture_sha256'] == prespec['fixture_sha256']
        and timing['autograd_qualified'] is False and timing['automatic_promotion'] is False
        and timing['training_speedup_inferred'] is False and timing['training_quality_qualified'] is False,
        'Separate forward-only GELU timing prerequisite differs')
    require(operation['schema'] == 'e2b_gelu_product_autograd_independent_readout_v1'
        and operation['status'] == 'FULL_FIRST_ORDER_LOCAL_VJP_BYTES_EXACT_RETAINED_CASES'
        and all(operation[key] is True for key in ('all_required_operation_checks_pass',
            'both_architectures_all_required_gates_pass', 'first_order_autograd_qualified_for_declared_cases_only'))
        and all(operation[key] is False for key in ('higher_order_autograd_qualified',
            'actual_wide_model_inputs_captured', 'performance_qualified', 'training_quality_qualified', 'automatic_promotion'))
        and operation['evidence']['operation_plan_sha256'] == operation_plan_sha
        and operation_plan['kernel'] == plan['gelu_forward_kernel']
        and operation_plan['source_sha256'].get(plan['gelu_kernel']) == plan['source_sha256'][plan['gelu_kernel']]
        and operation_plan['source_sha256'].get(plan['gelu_forward_kernel']) == timing['kernel_sha256'],
        'Separate exact first-order local VJP/source prerequisite differs')
    cases = {(stage['physical_GPU'], stage['case'], tuple(stage['shape'])) for stage in operation['stages']}
    require(cases == {(gpu, label, shape) for gpu in (1, 4) for label, shape in (
        ('captured_narrow', (1, 7892, 6144)), ('retained_prefix_narrow', (1, 1024, 6144)),
        ('duplicated_prefix_wide', (1, 1024, 12288)))} and len(operation['stages']) == 6
        and all(stage['native_candidate_full_bytes'] == {'Z': True, 'gG': True, 'gU': True}
            and stage['all_ten_outputs_finite'] is True for stage in operation['stages']),
        'GELU declared retained/prefix/duplicated wide case coverage differs')


def prepared_source():
    require(basis.stats.sha(SOURCE) == SOURCE_SHA, 'Frozen exact six-update basis reader changed')
    code = SOURCE.read_text()
    tree = ast.parse(code)
    witness = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'mul_witnesses')
    lines = code.splitlines(keepends=True)
    code = ''.join(lines[:witness.lineno - 1]) + ''.join(lines[witness.end_lineno:])
    start = code.index("    require(plan['component_timing_admission'] == prespec['component_timing_admission']")
    end = code.index("    for key, value in preparation['resources'].items():", start)
    code = code[:start] + '    prerequisites(item, plan, prespec)\n' + code[end:]
    substitutions = (
        ("ENTRY = str(HERE / 'e2b_paired_mlp_mul_sft_resume_20261008.py')", 'ENTRY = ' + repr(ENTRY)),
        ("ENTRY_SHA = '92958e2fad86fd50ae963d299380768fa08f339b72942add5b4bf73012b668fd'", 'ENTRY_SHA = ' + repr(ENTRY_SHA)),
        ('mul_witnesses(', 'gelu_witnesses('), ('--mul-arm', '--gelu-arm'),
        ("'mul_arm'", "'gelu_arm'"), ("('mul', 'paired-mul-runtime')", "('gelu', 'gelu-product-runtime')"),
        ("runtime['mul']", "runtime['gelu']"), ("'paired'", "'fused'"),
        ('e2b_paired_mul_exact_SFT_readout_v1', 'e2b_gelu_product_exact_SFT_readout_v1'),
        ('e2b_paired_mul_readout_preparation_v1', 'e2b_gelu_product_SFT_readout_preparation_v1'),
        ('{46, 47}', '{36, 37}'), ('PairedMul', 'GELU/product'))
    for before, after in substitutions:
        require(before in code, 'Exact basis substitution seam disappeared: ' + before)
        code = code.replace(before, after)
    return code


def prepared():
    namespace = {'__name__': '_e2b_gelu_product_exact_readout', '__file__': str(Path(__file__).resolve()),
        'gelu_witnesses': gelu_witnesses, 'prerequisites': prerequisites}
    exec(compile(prepared_source(), str(SOURCE) + ':prospective-gelu-seams', 'exec'), namespace)
    original = namespace['analyze']
    def analyze(prespec):
        result = original(prespec)
        result['separate_prerequisites'] = {field: prespec[field] for field in
            ('component_timing_admission', 'operation_admission', 'local_vjp_operation_plan')}
        result['complete_autograd_component_timing_measured'] = False
        result['actual_wide_current_norm_training_exact_regression_pass'] = True
        result['limits'].append('Existing component timing measures forward A/Z only; local VJP admission is separate. '
            'Full six-update comparison measures complete training; no autograd API timing is inferred.')
        return result
    namespace['analyze'] = analyze
    return namespace


if __name__ == '__main__':
    prepared()['main']()
