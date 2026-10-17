"""Experimental actor-only grouped-KV decode with actual-input FP64 gates."""


def allowed_mask(torch, mask, query, key):
    batch, _, length, _ = key.shape
    if mask is None:
        return torch.ones((batch, 1, 1, length), dtype=torch.bool, device=query.device)
    if mask.ndim != 4 or mask.shape[0] not in (1, batch) or mask.shape[1] not in (1, 8) or mask.shape[-2:] != (1, length):
        raise ValueError('Native one-query global mask required')
    if mask.dtype != torch.bool:
        # Native additive masks may contain only zero or an exclusion sentinel.
        # Reject a soft attention bias instead of silently changing its meaning.
        if not bool(((mask == 0) | torch.isneginf(mask) | (mask == torch.finfo(mask.dtype).min)).all()):
            raise ValueError('A soft additive attention bias is not supported')
        mask = mask == 0
    return mask.expand(batch, mask.shape[1], 1, length)


def qualify(torch, query, key, value, mask, candidate, native, output, layer):
    q, k, v = [x.detach().cpu().double() for x in (query, key, value)]
    assert q.shape[1:] == (8, 1, 512) and k.shape[1] == 1
    scores = q.reshape(q.shape[0], 1, 8, 512) @ k.transpose(-1, -2)
    allowed = mask.cpu().expand(q.shape[0], 8, 1, k.shape[2]).reshape(q.shape[0], 1, 8, k.shape[2])
    probabilities = scores.masked_fill(~allowed, float('-inf')).softmax(-1)
    reference = (probabilities @ v).reshape_as(q)
    rows = []
    for label, tensor in (('native', native), ('candidate', candidate)):
        tensor = tensor.detach().cpu().double()
        error = (tensor-reference).abs()
        rms = max(float(reference.square().mean().sqrt()), 1e-30)
        rows.append(dict(provider=label, finite=bool(torch.isfinite(tensor).all()),
            relative_l2=float(error.norm())/max(float(reference.norm()), 1e-30),
            maximum_over_reference_rms=float(error.max())/rms,
            quantiles_over_reference_rms=torch.quantile(error.flatten()/rms,
                torch.tensor([.5, .9, .99, .999, 1.], dtype=torch.float64)).tolist()))
    a, b = rows
    passed = (all(r['finite'] and r['relative_l2'] <= .01 and r['maximum_over_reference_rms'] <= .25 for r in rows)
        and b['relative_l2'] <= max(.003, 1.25*a['relative_l2'])
        and b['maximum_over_reference_rms'] <= max(.02, 1.25*a['maximum_over_reference_rms']))
    record = dict(layer=layer, shape=list(query.shape), key_shape=list(key.shape),
        actual_actor_inputs=True, comparisons=rows, passed=passed,
        tolerances_declared_before_evaluation=dict(relative_l2=.01,maximum_over_reference_rms=.25,
            relative_l2_native_multiplier=1.25,relative_l2_floor=.003,
            maximum_native_multiplier=1.25,maximum_floor=.02))
    torch.save(dict(query=query.cpu(), key=key.cpu(), value=value.cpu(), mask=mask.cpu(),
        native=native.cpu(), candidate=candidate.cpu(), reference=reference, record=record),
        output/f'actor-grouped-decode-layer{layer}-gate.pt')
    if not passed:
        raise ValueError('Actual actor grouped-decode gate failed: '+str(record))
    return record


def install(torch, result, output):
    import triton
    import grouped_decode
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    operation, _ = grouped_decode.create_candidate(torch, triton)
    original = ALL_ATTENTION_FUNCTIONS['sdpa']
    state = dict(calls=0, gates={}, restored=False, training_quality_qualified=False)
    result['grouped_decode'] = state

    def routed(module, query, key, value, mask, dropout=0., scaling=None, **kwargs):
        if (module.training or torch.is_grad_enabled() or query.shape[2] != 1
                or module.is_sliding or query.shape[-1] != 512):
            return original(module, query, key, value, mask, dropout=dropout, scaling=scaling, **kwargs)
        if dropout != 0. or scaling != 1.:
            raise ValueError('Native actor scale1 and dropout0 required')
        allowed = allowed_mask(torch, mask, query, key)
        candidate = operation(query, key, value, allowed, query_offset=key.shape[2]-1,
            valid_start=0, valid_end=key.shape[2], training=False)
        layer = int(module.layer_idx)
        if layer not in state['gates']:
            native = original(module, query, key, value, mask, dropout=dropout, scaling=scaling, **kwargs)[0]
            state['gates'][layer] = qualify(torch, query, key, value, allowed,
                candidate, native.transpose(1, 2), output, layer)
        state['calls'] += 1
        return candidate.transpose(1, 2).contiguous(), None

    ALL_ATTENTION_FUNCTIONS['sdpa'] = routed

    def restore():
        if ALL_ATTENTION_FUNCTIONS['sdpa'] is not routed:
            raise RuntimeError('Owned grouped-decode binding changed')
        ALL_ATTENTION_FUNCTIONS['sdpa'] = original
        state['restored'] = True

    return state, restore
