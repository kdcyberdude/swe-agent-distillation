"""Opt-in frozen E2B PLE table offload with one bounded device lookup cache.

The tied token embedding/LM head remains untouched. Lookup values and their
native BF16 GPU scaling are preserved; no embedding work earns FLOP credit.
The original table device and class method are restored on exit.
"""
from contextlib import contextmanager


def stamp(tensor):
    return (id(tensor), tensor.data_ptr(), tensor._version, tuple(tensor.shape),
            tensor.dtype, tensor.device)


def input_stamp(tensor):
    return (tensor.data_ptr(), tensor._version, tuple(tensor.shape), tuple(tensor.stride()),
            tensor.dtype, tensor.device)


@contextmanager
def binding(torch, gemma, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit frozen PLE table offload required')
    cls = gemma.Gemma4TextScaledWordEmbedding
    original = cls.forward
    record = None
    state = dict(lookups=0, cache_hits=0, cache_misses=0, cache_bytes=0,
                 peak_cache_bytes=0, max_cache_bytes=640 * 2**20,
                 offloaded_table_bytes=0, restored=False)

    def forward(module, input_ids):
        nonlocal record
        if module.embedding_dim != 35 * 256:
            return original(module, input_ids)
        if (module.weight.requires_grad or module.weight.dtype != torch.bfloat16
                or input_ids.ndim != 2 or input_ids.shape[0] != 1
                or not 0 < input_ids.shape[1] <= 32768 or input_ids.dtype != torch.int64
                or module.max_norm is not None or module.sparse):
            raise ValueError('Frozen BF16 single-document E2B PLE lookup required')
        state['lookups'] += 1
        if record is None:
            with torch.no_grad():
                result = original(module, input_ids)
                device = module.weight.device
                host = module.weight.detach().cpu()
                # DDP has already initialized. This parameter is frozen and is
                # absent from its gradient reducer; the same Parameter survives.
                module.weight.data = host
            record = dict(module=module, device=device, weight_stamp=stamp(module.weight),
                          ids=input_ids, ids_stamp=input_stamp(input_ids), output=result.detach())
            if device.type == 'cuda':
                state['offloaded_table_bytes'] = host.numel() * host.element_size()
            state['cache_misses'] += 1
        else:
            if record['module'] is not module or stamp(module.weight) != record['weight_stamp']:
                raise RuntimeError('Owned frozen PLE table changed')
            if input_stamp(input_ids) == record['ids_stamp']:
                state['cache_hits'] += 1
            else:
                with torch.no_grad():
                    result = torch.nn.functional.embedding(input_ids.detach().cpu(),
                        module.weight, module.padding_idx).to(input_ids.device)
                    result = result * module.embed_scale.to(device=result.device, dtype=result.dtype)
                record.update(ids=input_ids, ids_stamp=input_stamp(input_ids), output=result.detach())
                state['cache_misses'] += 1
        state['cache_bytes'] = record['output'].numel() * record['output'].element_size()
        state['peak_cache_bytes'] = max(state['peak_cache_bytes'], state['cache_bytes'])
        if state['cache_bytes'] > state['max_cache_bytes']:
            raise RuntimeError('PLE lookup cache exceeds its fixed output bound')
        # Callers may mutate their result or its views without corrupting the
        # next update's frozen lookup. No graph or activation alias is retained.
        return record['output'].clone()

    cls.forward = forward
    try:
        yield state
    finally:
        owned = cls.forward is forward
        cls.forward = original
        if record is not None:
            module, device = record['module'], record['device']
            record.clear()
            with torch.no_grad():
                module.weight.data = module.weight.detach().to(device)
        state['cache_bytes'] = 0
        state['restored'] = True
        if not owned:
            raise RuntimeError('Owned PLE lookup binding changed')
