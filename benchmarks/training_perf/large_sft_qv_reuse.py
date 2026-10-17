"""Reuse exact native local V slices produced by the preceding Q tile GEMMs."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
from types import MethodType


def identity(tensor):
    # Q/V split() calls create new view objects over the same immutable input.
    return (tensor.untyped_storage().data_ptr(), tensor.data_ptr(), tensor.storage_offset(),
            tuple(tensor.shape), tuple(tensor.stride()), tensor._version,
            str(tensor.dtype), str(tensor.device))


@contextmanager
def binding(policy, native, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit native local Q/V sibling reuse required')
    path = Path(__file__).parent / 'research/sft31-current-grouped-training-binding-resume-20261009-reuse-helper-v1.py'
    spec = importlib.util.spec_from_file_location('qv_native_source', path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    source = Path(native.__file__).read_text()
    import hashlib
    if hashlib.sha256(source.encode()).hexdigest() != helper.NATIVE_SHA:
        raise ValueError('Frozen native Marlin source required')
    before = '    return value[..., start:stop].contiguous()'
    assert source.count(before) == 1
    fork = source.replace(before, '    return _qv_capture(value, inputs, spec, start, stop)', 1)
    state = dict(layer=None, cache={}, bytes=0)
    stats = dict(hits=0, captured_tiles=0, lifetimes=0, maximum_bytes=0,
                 missed_tiles=0, arithmetic_changed=False)
    original = native._native_forward

    def capture(value, inputs, descriptor, start, stop):
        if state['layer'] == descriptor['layer'] and descriptor['stem'].endswith('.q_proj'):
            assert descriptor['group_shape'] == (16384, 5376) and (start, stop) == (0, 8192)
            key = identity(inputs)
            assert key not in state['cache'] and 0 < inputs.shape[-2] <= 1024
            sibling = value[..., 12288:16384].contiguous()
            assert not sibling.requires_grad and sibling.grad_fn is None
            size = sibling.numel() * sibling.element_size()
            assert state['bytes'] + size <= 32768 * 4096 * 2
            state['cache'][key] = (sibling, identity(sibling))
            state['bytes'] += size
            stats['maximum_bytes'] = max(stats['maximum_bytes'], state['bytes'])
            stats['captured_tiles'] += 1
        return value[..., start:stop].contiguous()

    namespace = {**vars(native), '_qv_capture': capture,
                 '_native_prepared': lambda *args: native._native_prepared(*args)}
    exec(compile(helper.function_source(fork), str(__file__) + ':native_slice', 'exec'), namespace)
    full = namespace['_native_forward']

    def forward(inputs, descriptor):
        if state['layer'] != descriptor['layer']:
            return original(inputs, descriptor)
        if descriptor['stem'].endswith('.q_proj'):
            return full(inputs, descriptor)
        if descriptor['stem'].endswith('.v_proj'):
            assert descriptor['group_shape'] == (16384, 5376) and descriptor['output_slice'] == (12288, 16384)
            found = state['cache'].pop(identity(inputs), None)
            if found is not None:
                value, stamp = found
                assert identity(value) == stamp, 'Cached represented V output mutated'
                state['bytes'] -= value.numel() * value.element_size()
                stats['hits'] += 1
                return value
            stats['missed_tiles'] += 1
        return original(inputs, descriptor)

    restores = []
    native._native_forward = forward
    try:
        selected = [layer.self_attn for layer in policy.text_model.layers if layer.self_attn.v_proj is not None]
        assert len(selected) == 50
        for module in selected:
            old = module.forward
            def attention(_module, *args, _old=old, **kwargs):
                assert state['layer'] is None and not state['cache']
                state['layer'] = _module.layer_idx
                stats['lifetimes'] += 1
                try:
                    return _old(*args, **kwargs)
                finally:
                    state.update(layer=None, cache={}, bytes=0)
            replacement = MethodType(attention, module)
            restores.append((module, old, replacement))
            module.forward = replacement
        yield stats
    finally:
        for module, old, replacement in reversed(restores):
            assert module.forward is replacement
            module.forward = old
        assert native._native_forward is forward
        native._native_forward = original
        state.update(layer=None, cache={}, bytes=0)
        stats['restored'] = True
