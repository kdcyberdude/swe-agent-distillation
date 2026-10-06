"""Disabled full-backward attention scope; original arithmetic and long fallback."""
from contextlib import contextmanager

ORIGINAL = 'gemma_tiled_efficient_training_v8'
BACKEND = 'gemma_V8_eight_stable_streams_component_v1'
_ACTIVE = False


@contextmanager
def attention_scope(policy, device, *, enabled=False, qualification=None):
    global _ACTIVE
    state = {'enabled': enabled, 'all61_original_configs_restored': False, 'scope_statistics': None}
    if not enabled:
        yield state
        return
    if _ACTIVE or not qualification or qualification.get('both_actual_eight_stream_components_qualified') is not True:
        raise RuntimeError('One scope and both actual eight-stream global/local closed strict components required')
    import gemma_V8_eight_stable_streams_component_v1 as leaf
    configs = [policy.config, *[layer.self_attn.config for layer in policy.text_model.layers]]
    if len(configs) != 61 or any(config._attn_implementation != ORIGINAL for config in configs):
        raise RuntimeError('All61 actual original V8 configs required before the bounded branch')
    distinct = {id(config): config for config in configs}
    if leaf.register_training_backend() != BACKEND:
        raise RuntimeError('Exact original-call eight-stream leaf required')
    _ACTIVE = True
    try:
        with leaf.stream_scope(device):
            for config in distinct.values(): config._attn_implementation = BACKEND
            try:
                yield state
            finally:
                for config in distinct.values(): config._attn_implementation = ORIGINAL
                state['all61_original_configs_restored'] = all(config._attn_implementation == ORIGINAL for config in configs)
    finally:
        _ACTIVE = False
    stats = leaf.scope_readout()
    if not (stats['closed'] is True and stats['state_cleared'] is True and stats['all_streams_fenced'] is True
            and stats['fenced_streams'] == [True] * 8 and len(set(stats['stream_handles'])) == 8
            and stats['eligible_backwards'] > 0 and stats['eligible_forwards'] >= stats['eligible_backwards']
            and stats['inner_calls'] == stats['drained_calls'] > 0 and stats['max_pending_calls'] == 8):
        raise RuntimeError('Actual used stable streams must fully drain/fence/clear before gradient inspection or Step')
    state['scope_statistics'] = stats


def require_closed():
    if _ACTIVE: raise RuntimeError('Attention scope remains live before gradient inspection or Step')
