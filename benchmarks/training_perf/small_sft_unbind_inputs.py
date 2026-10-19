"""Use one disjoint-view backward for the original per-layer input tensor.

Only native forward graph construction changes: one unbind replaces repeated
full-tensor select/slice backwards. Existing decorators and all matrix products
remain. The installed module file is never edited.
"""
import ast
from contextlib import contextmanager
import hashlib
import inspect
import linecache
import textwrap


def rewrite(source):
    before = '        per_layer_inputs = self.project_per_layer_inputs(inputs_embeds, per_layer_inputs)'
    edits = [(before, before + '\n        per_layer_inputs = per_layer_inputs.unbind(dim=2)'),
             ('per_layer_inputs[:, :, i, :]', 'per_layer_inputs[i]')]
    changed = source
    for old, new in edits:
        if changed.count(old) != 1:
            raise ValueError('Exact original per-layer projection and indexing required')
        changed = changed.replace(old, new, 1)
    inverse = changed
    for old, new in reversed(edits):
        inverse = inverse.replace(new, old, 1)
    if inverse != source:
        raise ValueError('Unbind forward source inverse failed')
    return changed


@contextmanager
def binding(gemma, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit per-layer unbind experiment required')
    forward = inspect.unwrap(gemma.Gemma4TextModel.forward)
    original = forward.__code__
    if original.co_freevars:
        raise ValueError('Original module-owned forward without closure required')
    source = textwrap.dedent(inspect.getsource(forward))
    changed = rewrite(source)
    tree = ast.parse(changed)
    tree.body[0].decorator_list = []
    filename = __file__ + ':native_forward'
    linecache.cache[filename] = (len(changed), None, changed.splitlines(True), filename)
    namespace = dict(forward.__globals__)
    exec(compile(tree, filename, 'exec'), namespace)
    replacement = namespace[forward.__name__].__code__
    if replacement.co_freevars:
        raise ValueError('Unbind replacement unexpectedly captured a closure')
    state = dict(restored=False, source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                 changed_sha256=hashlib.sha256(changed.encode()).hexdigest(),
                 scope='One native unbind along layer dimension, tuple indexing thereafter. Existing decorators preserved; no matrix/arithmetic/objective change.')
    forward.__code__ = replacement
    try:
        yield state
    finally:
        owned = forward.__code__ is replacement
        forward.__code__ = original
        state['restored'] = True
        if not owned:
            raise RuntimeError('Native forward code ownership changed')
