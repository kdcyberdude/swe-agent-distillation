"""Retain only the last layer's graph in each original four-layer replay.

The tail consumes its saved graph first, before earlier layers recompute.
Its explicit backward entry keeps the original raw-weight visitation protocol.
"""
from contextlib import contextmanager
import inspect
import linecache
from types import MethodType

GUARD_BEFORE = 'not all(layer.gradient_checkpointing for layer in self.layers)'
GUARD_AFTER = ('not (all(layer.gradient_checkpointing for layer in self.layers) or '
               'all(layer.gradient_checkpointing == (i % 4 != 3) for i, layer in enumerate(self.layers)))')


def grouped_forward(function):
    """Admit precisely the saved-tail pattern as well as original evaluation."""
    source = inspect.getsource(function)
    assert source.count(GUARD_BEFORE) == 1 and GUARD_AFTER not in source
    changed = source.replace(GUARD_BEFORE, GUARD_AFTER, 1)
    assert changed.replace(GUARD_AFTER, GUARD_BEFORE, 1) == source
    filename = str(__file__) + ':saved_tail_grouped_forward'
    linecache.cache[filename] = (len(changed), None, changed.splitlines(True), filename)
    namespace = dict(function.__globals__)
    exec(compile(changed, filename, 'exec'), namespace)
    return namespace[function.__name__]


@contextmanager
def binding(policy, weights, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit four-layer saved-tail checkpoint admission required')
    layers = policy.text_model.layers
    assert len(layers) == 60 and all(layer.gradient_checkpointing for layer in layers)
    selected = [layers[i] for i in range(3, 60, 4)]
    original = weights.recompute
    stats = dict(saved_tail_entries=0, layers=list(range(3, 60, 4)), arithmetic_changed=False)

    @contextmanager
    def recompute(_weights):
        with original():
            yield
        assert _weights.cursor.stage == 'inner_backward' and not _weights.cursor.layers
        _weights.enter_layer(_weights.cursor.window[1] + 3)
        stats['saved_tail_entries'] += 1

    replacement = MethodType(recompute, weights)
    for layer in selected:
        layer.gradient_checkpointing = False
    weights.recompute = replacement
    try:
        yield stats
    finally:
        assert weights.recompute is replacement
        weights.recompute = original
        for layer in selected:
            assert layer.gradient_checkpointing is False
            layer.gradient_checkpointing = True
        stats['restored'] = True
