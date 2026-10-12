"""Default-off first-prefill metadata observer; caller supplies existing runtime."""
import functools
import json
import os
from pathlib import Path


def install(torch, model, registry, path, cuda_ids, *, enabled=False):
    if not enabled:
        return lambda: None
    assert 1 <= len(cuda_ids) <= 6 and len(set(cuda_ids)) == len(cuda_ids) and all(type(i) is int and 0 <= i <= 5 for i in cuda_ids)
    path = Path(path)
    assert not path.exists() and path.parent.is_dir()
    owners = [m for m in model.modules() if type(m).__name__ == 'Gemma4TextAttention']
    assert owners and all(type(m.is_sliding) is bool for m in owners)
    original = registry['sdpa']
    state = dict(schema='baseline32k_first_prefill_memory_witness_v1', events=[],
                 closed=False, restored=False, metadata_errors=[],
                 scope='Allocator and view metadata only; no values, synchronization, bandwidth or MFU')
    selected, active, forwards = {}, set(), []

    def flush():
        raw = json.dumps(state, sort_keys=True).encode()
        assert len(raw) <= 65536
        temporary = path.with_suffix(path.suffix + '.tmp')
        with temporary.open('wb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        temporary.replace(path)

    def view(tensor):
        if tensor is None:
            return None
        shape, stride = list(tensor.shape), list(tensor.stride())
        assert shape and all(type(i) is int and i > 0 for i in shape)
        assert all(type(i) is int and i >= 0 for i in stride)
        return dict(shape=shape, stride=stride, dtype=str(tensor.dtype), device=str(tensor.device),
                    layout=str(tensor.layout), storage_nbytes=tensor.untyped_storage().nbytes())

    def emit(stage, module, **tensors):
        try:
            group = 'local' if module.is_sliding else 'global'
            assert sum(e['group'] == group for e in state['events']) < 4
            state['events'].append(dict(stage=stage, group=group, layer=module.layer_idx,
                tensors={k: view(v) for k, v in tensors.items()}, allocator=[dict(device=i,
                allocated=torch.cuda.memory_allocated(i), reserved=torch.cuda.memory_reserved(i),
                max_allocated=torch.cuda.max_memory_allocated(i),
                max_reserved=torch.cuda.max_memory_reserved(i)) for i in cuda_ids]))
            flush()
        except Exception as error:
            if len(state['metadata_errors']) < 8:
                state['metadata_errors'].append(dict(stage=stage, error=repr(error)[:512]))

    def failure(stage, error):
        state.setdefault('failure', dict(stage=stage, error=repr(error)[:2048]))
        try: flush()
        except Exception: pass

    def wrap(module, native):
        @functools.wraps(native)
        def forward(*args, **kwargs):
            if torch.compiler.is_compiling():
                return native(*args, **kwargs)
            hidden = kwargs.get('hidden_states', args[0] if args else None)
            group = 'local' if module.is_sliding else 'global'
            if group in selected or hidden is None or type(hidden.shape[-2]) is not int or hidden.shape[-2] <= 1:
                return native(*args, **kwargs)
            selected[group] = id(module); active.add(id(module))
            emit('attention_entry', module, hidden=hidden, mask=kwargs.get('attention_mask', args[2] if len(args) > 2 else None))
            try:
                output = native(*args, **kwargs)
                emit('attention_exit', module, output=output[0])
                return output
            except BaseException as error:
                failure('attention_forward', error); raise
            finally:
                active.discard(id(module))
        return forward

    def routed(module, query, key, value, attention_mask, *args, **kwargs):
        observed = id(module) in active and not torch.compiler.is_compiling()
        if observed: emit('mask_router_entry', module, query=query, key=key, value=value, mask=attention_mask)
        try:
            output = original(module, query, key, value, attention_mask, *args, **kwargs)
            if observed: emit('mask_router_exit', module, output=output[0])
            return output
        except BaseException as error:
            if observed: failure('sdpa_router', error)
            raise

    for module in owners:
        native = module.forward; observed = wrap(module, native)
        forwards.append((module, native, observed)); module.forward = observed
    registry['sdpa'] = routed
    def restore():
        assert registry['sdpa'] is routed and all(m.forward is o for m, n, o in forwards)
        registry['sdpa'] = original
        for module, native, observed in forwards: module.forward = native
        state.update(closed=True, restored=True); flush()
    return restore
