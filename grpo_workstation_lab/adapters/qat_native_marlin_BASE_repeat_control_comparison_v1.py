"""One original baseline repeat and cache branch, same six calls/state/RNG."""
import qat_native_marlin_BASE_partial_comparison_v1 as original

prepare = original.prepare
factory25_scope = original.factory25_scope
storage = original.storage
BRANCHES = ('baseline0', 'baseline1', 'whole_cpu_cache')


def run_branch(policy, optimizer, inputs, device, audit_directory, source_pins, branch):
    import torch
    if branch not in BRANCHES:
        raise ValueError('Exactly baseline0/baseline1/cache bounded control required')
    requested = inputs['control_deterministic_algorithms']
    if (torch.are_deterministic_algorithms_enabled() != requested
        or torch.is_deterministic_algorithms_warn_only_enabled()):
        raise ValueError('The identical declared deterministic setting must cover every branch')
    result = original.run_branch(policy, optimizer, inputs, device, audit_directory, source_pins,
        'whole_cpu_cache' if branch == 'whole_cpu_cache' else 'baseline')
    if branch == 'baseline0':
        inputs['_control_baseline0_buffers'] = result['cache_profile']['prepared_buffers']
        inputs['_control_baseline0_outputs'] = result['actual_learner_selected_forward_outputs']
    elif result['cache_profile']['prepared_buffers'] != inputs['_control_baseline0_buffers']:
        raise RuntimeError('Baseline repeat/cache must preserve all240 original prepared buffer bytes')
    return {**result, 'branch': branch, 'comparison_control': True,
        'control_deterministic_algorithms': requested, 'control_deterministic_warn_only': False,
        'all240_buffers_match_baseline0': branch != 'baseline0',
        'selected_outputs_exact_equal_to_baseline0': branch != 'baseline0'
            and result['actual_learner_selected_forward_outputs'] == inputs['_control_baseline0_outputs'],
        'cause_isolated': False, 'new_gradient_tolerance': None, 'production_admission': False,
        'complete_group_backward': False, 'complete_cycle_verified': False,
        'full_K6_speed_qualification': False, 'end_to_end_half_elapsed_verified': False}
