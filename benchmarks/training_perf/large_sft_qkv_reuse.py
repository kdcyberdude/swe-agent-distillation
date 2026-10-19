"""Reuse native K/V slices from Q tile GEMMs within one attention invocation.

K's M geometry changes from full-document to original Q tiles. Same-input
native-output identity is a prerequisite; whole-model qualification is separate.
"""
from contextlib import contextmanager
import hashlib
import importlib.util
from pathlib import Path
from types import MethodType

try:
    from .large_sft_qv_reuse import identity
except ImportError:
    from large_sft_qv_reuse import identity


@contextmanager
def binding(policy, native, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit native Q/K/V output reuse required')
    path = Path(__file__).parent / 'research/sft31-current-grouped-training-binding-resume-20261009-reuse-helper-v1.py'
    spec = importlib.util.spec_from_file_location('qkv_native_source', path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    source = Path(native.__file__).read_text()
    assert hashlib.sha256(source.encode()).hexdigest() == helper.NATIVE_SHA
    before = '    return value[..., start:stop].contiguous()'
    assert source.count(before) == 1
    fork = source.replace(before, '    return _capture_qkv(value, inputs, spec, start, stop)', 1)
    state = dict(layer=None)
    stats = dict(hits=0, K_hits=0, V_hits=0, captured_tiles=0, lifetimes=0,
                 maximum_bytes=0, missed_tiles=0, K_M_geometry_changed=True)
    original = native._native_forward

    def capture(value, inputs, descriptor, start, stop):
        assert state['layer'] == descriptor['layer'] and start == 0
        hidden = state['hidden']
        assert inputs.dtype == hidden.dtype == native.torch.bfloat16
        assert inputs.untyped_storage().data_ptr() == hidden.untyped_storage().data_ptr()
        assert inputs._version == hidden._version and inputs.shape[0] == 1 and inputs.shape[-1] == 5376
        delta = inputs.storage_offset() - hidden.storage_offset()
        assert delta >= 0 and delta % 5376 == 0
        row, length = delta // 5376, inputs.shape[1]
        assert row == state['written'] and 0 < length <= 1024 and row + length <= hidden.shape[1]
        qcount, kcount = state['qcount'], state['kcount']
        assert (start, stop) == (0, qcount) and descriptor['group_shape'] == (qcount + 2*kcount, 5376)
        state['K'][:, row:row+length].copy_(value[..., qcount:qcount+kcount])
        state['written'] += length
        state['K_stamp'] = identity(state['K'])
        if state['has_v']:
            sibling = value[..., qcount+kcount:qcount+2*kcount].contiguous()
            state['V'][identity(inputs)] = (sibling, identity(sibling))
            state['bytes'] += sibling.numel() * sibling.element_size()
        stats['maximum_bytes'] = max(stats['maximum_bytes'], state['bytes'])
        assert state['bytes'] <= 32768 * 4096 * 4
        stats['captured_tiles'] += 1
        return value[..., start:stop].contiguous()

    namespace = {**vars(native), '_capture_qkv': capture,
                 '_native_prepared': lambda *args: native._native_prepared(*args)}
    exec(compile(helper.function_source(fork), str(__file__) + ':native_slice', 'exec'), namespace)
    full = namespace['_native_forward']

    def forward(inputs, descriptor):
        if state['layer'] != descriptor['layer']:
            return original(inputs, descriptor)
        if descriptor['stem'].endswith('.q_proj'):
            return full(inputs, descriptor)
        if descriptor['stem'].endswith('.k_proj'):
            if (identity(inputs) == state['hidden_stamp'] and state['written'] == inputs.shape[1]
                    and identity(state['K']) == state['K_stamp']):
                result, state['K'] = state['K'], None
                state['bytes'] -= result.numel() * result.element_size()
                stats['K_hits'] += 1
                stats['hits'] += 1
                return result
            stats['missed_tiles'] += 1
        if descriptor['stem'].endswith('.v_proj'):
            found = state['V'].pop(identity(inputs), None)
            if found is not None:
                result, stamp = found
                assert identity(result) == stamp
                state['bytes'] -= result.numel() * result.element_size()
                stats['V_hits'] += 1
                stats['hits'] += 1
                return result
            stats['missed_tiles'] += 1
        return original(inputs, descriptor)

    restores = []
    native._native_forward = forward
    try:
        modules = [layer.self_attn for layer in policy.text_model.layers]
        assert len(modules) == 60
        for module in modules:
            old = module.forward
            def attention(_module, *args, _old=old, **kwargs):
                assert state['layer'] is None
                hidden = args[0] if args else kwargs['hidden_states']
                qcount, kcount = (8192, 4096) if _module.v_proj is not None else (16384, 2048)
                key = native.torch.empty((1, hidden.shape[1], kcount), device=hidden.device, dtype=hidden.dtype)
                state.update(layer=_module.layer_idx, hidden=hidden, hidden_stamp=identity(hidden),
                             qcount=qcount, kcount=kcount, has_v=_module.v_proj is not None,
                             K=key, V={}, written=0, bytes=key.numel()*key.element_size())
                stats['lifetimes'] += 1
                try:
                    return _old(*args, **kwargs)
                finally:
                    state.clear()
                    state['layer'] = None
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
        state.clear()
        state['layer'] = None
        stats['restored'] = True
