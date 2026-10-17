"""Pin a bounded prefix of native prepared GPU weights during decode only."""


def install(torch, native, audit,capacity=4*2**30,headroom=5*2**30):
    original = native._native_prepared
    pinned, budget = {}, 0
    used, enabled = 0, False

    def prepared(spec, device):
        nonlocal used
        key = (spec['path'], spec['group_stems'], spec['group_shape'])
        if enabled and not torch.is_grad_enabled() and key in pinned:
            native.require(native.checkpoint_stat(spec['path']) == spec['checkpoint_stat'],
                           'Immutable native checkpoint stat changed')
            audit['qat_decode_weight_cache_hits'] += 1
            return pinned[key]
        values = original(spec, device)
        size = sum(v.numel()*v.element_size() for v in values)
        if enabled and not torch.is_grad_enabled() and used+size <= budget:
            pinned[key] = values
            used += size
            audit['qat_decode_weight_cache_bytes'] = used
        return values

    def begin():
        nonlocal budget, enabled
        # Caller has retired full-prefill states and cleared the one-layer
        # packed cache. Dynamic KV updates and stream allocator reservations
        # need headroom beyond their live tensor bytes on the24GiB cards.
        free, _ = torch.cuda.mem_get_info()
        budget = min(capacity, max(0, free-headroom))
        enabled = True
        audit.update(qat_decode_weight_cache_budget_bytes=budget,
                     qat_decode_weight_cache_headroom_bytes=headroom,
                     qat_decode_weight_cache_hits=0, qat_decode_weight_cache_bytes=0)

    def clear():
        nonlocal used, enabled
        enabled = False
        pinned.clear()
        used = 0

    native._native_prepared = prepared

    def restore():
        clear()
        if native._native_prepared is not prepared:
            raise ValueError('Native preparation binding changed unexpectedly')
        native._native_prepared = original
    return begin, clear, restore
