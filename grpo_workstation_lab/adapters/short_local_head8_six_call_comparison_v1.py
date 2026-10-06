"""Same-state selected six-call head8 diagnostic; storage and objective unchanged."""
from contextlib import contextmanager

import gemma_short_local_head8_attention_v1 as attention
import qat_native_marlin_BASE_partial_comparison_v1 as original

prepare, storage = original.prepare, original.storage
selected_schedule, selected_keys = original.selected_schedule, original.selected_keys
BRANCHES = ('baseline0', 'baseline1', 'short_local_head8')


@contextmanager
def attention_scope(policy, branch):
    attention.require_common_determinism()
    layers = list(policy.text_model.layers)
    if len(layers) != 60:
        raise ValueError('Original full60-layer factory25 policy required')
    configs = {id(config): config for config in [policy.config, *[layer.self_attn.config for layer in layers]]}
    if any(config._attn_implementation != attention.baseline.NAME for config in configs.values()):
        raise ValueError('Every original attention config must be unchanged V8 before branch selection')
    if branch == 'short_local_head8':
        name = attention.register_training_backend()
        for config in configs.values(): config._attn_implementation = name
    try:
        yield
    finally:
        for config in configs.values(): config._attn_implementation = attention.baseline.NAME


def run_branch(policy, optimizer, inputs, device, audit_directory, source_pins, branch):
    if branch not in BRANCHES or inputs['control_deterministic_algorithms'] is not True:
        raise ValueError('Exactly repeated original baseline then head8 under strict COMMON backend required')
    attention.require_common_determinism()
    for rank in range(6):
        schedule = selected_schedule(inputs['rollouts'], inputs['advantages'], rank)
        if len(schedule) != 1 or not schedule[0][3] or len(schedule[0][1].input_ids) > attention.MAX_HEAD8_CONTEXT:
            raise ValueError('Prespecified first original call perrank must be within16384; no call replacement')
    with attention_scope(policy, branch):
        # All three branches retain the original bounded rolling CPU storage.
        result = original.run_branch(policy, optimizer, inputs, device, audit_directory, source_pins, 'baseline')
    if branch == 'baseline0':
        inputs['_head8_original_buffers'] = result['cache_profile']['prepared_buffers']
        inputs['_head8_original_outputs'] = result['actual_learner_selected_forward_outputs']
    elif result['cache_profile']['prepared_buffers'] != inputs['_head8_original_buffers']:
        raise RuntimeError('All240 prepared packed/scales bytes must equal first original baseline')
    return {**result, 'branch': branch, 'comparison_control': True,
        'control_deterministic_algorithms': True, 'control_deterministic_warn_only': False,
        'all240_buffers_match_baseline0': branch != 'baseline0',
        'selected_outputs_exact_equal_to_baseline0': branch != 'baseline0'
            and result['actual_learner_selected_forward_outputs'] == inputs['_head8_original_outputs'],
        'attention_backend': attention.NAME if branch == 'short_local_head8' else attention.baseline.NAME,
        'maximum_head8_context_inclusive': attention.MAX_HEAD8_CONTEXT,
        'runtime_storage_exception': None, 'whole_CPU_cache_enabled': False,
        'production_admission': False, 'new_gradient_tolerance': None, 'complete_group_backward': False,
        'complete_cycle_verified': False, 'full_K6_speed_qualification': False, 'end_to_end_half_elapsed_verified': False}
