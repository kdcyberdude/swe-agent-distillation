"""Save one decoder graph per group, preferring its global-attention layer."""
from contextlib import contextmanager
import inspect
import linecache
from types import MethodType

try:
    from . import large_sft_tail_checkpoint as tail
except ImportError:
    import large_sft_tail_checkpoint as tail

SAVED = tuple(next((i for i in range(start, start+4) if i % 6 == 5 and start < 40), start+3)
              for start in range(0, 60, 4))
GUARD = ('not (all(layer.gradient_checkpointing for layer in self.layers) or '
         'all(layer.gradient_checkpointing == (i not in _saved_global_layers) '
         'for i, layer in enumerate(self.layers)))')


def grouped_forward(function):
    source = inspect.getsource(function)
    assert source.count(tail.GUARD_BEFORE) == 1
    changed = source.replace(tail.GUARD_BEFORE, GUARD, 1)
    filename = str(__file__) + ':saved_global_grouped_forward'
    linecache.cache[filename] = (len(changed), None, changed.splitlines(True), filename)
    namespace = {**function.__globals__, '_saved_global_layers': SAVED}
    exec(compile(changed, filename, 'exec'), namespace)
    return namespace[function.__name__]


@contextmanager
def binding(policy, weights, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit saved global-layer checkpoint admission required')
    layers = policy.text_model.layers
    assert len(layers) == 60 and all(layer.gradient_checkpointing for layer in layers)
    stats = dict(layers=list(SAVED), selection='global_preferred', global_layers=8,
                 saved_tail_entries=0, inactive_cache_flushes=0, arithmetic_changed=False)
    restores = []
    handles = []
    original_recompute = weights.recompute
    @contextmanager
    def recompute(_weights):
        with original_recompute():
            yield
        start = _weights.cursor.window[1]
        if next(i for i in SAVED if start <= i < start+4) != start+3:
            import torch
            torch.cuda.empty_cache()
            stats['inactive_cache_flushes'] += 1
    replacement_recompute = MethodType(recompute, weights)
    weights.recompute = replacement_recompute
    for index in SAVED:
        layer, old = layers[index], layers[index].forward
        def forward(_layer, *args, _old=old, _index=index, **kwargs):
            result = _old(*args, **kwargs)
            if weights.cursor.stage == 'recompute':
                assert result.requires_grad
                fired = False
                def enter(gradient):
                    nonlocal fired
                    assert not fired and weights.cursor.stage == 'inner_backward'
                    fired = True
                    weights.enter_layer(_index)
                    stats['saved_tail_entries'] += 1
                    return gradient
                handles.append(result.register_hook(enter))
            return result
        replacement = MethodType(forward, layer)
        restores.append((layer, old, replacement))
        layer.gradient_checkpointing = False
        layer.forward = replacement
    try:
        yield stats
    finally:
        for handle in handles:
            handle.remove()
        if not weights.failed:
            assert weights.recompute is replacement_recompute
            weights.recompute = original_recompute
            for layer, old, replacement in reversed(restores):
                assert layer.forward is replacement and layer.gradient_checkpointing is False
                layer.forward = old
                layer.gradient_checkpointing = True
            stats['restored'] = True
        else:
            stats['restored'] = False
