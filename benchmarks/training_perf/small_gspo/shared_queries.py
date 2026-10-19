"""Experimental completion-only queries after E2B's shared-KV boundary.

All prompt keys/values and the original checkpoint graph remain differentiable.
Only query rows that cannot reach the completion loss are removed. In inference
prefill, retain only the last query row after all KV-producing layers. Callers
must keep this binding alive through backward and account for the reduced work.
"""


def install(torch, model, *, prefill=False):
    decoders = [m for m in model.modules() if type(m).__name__ == 'Gemma4TextModel']
    if len(decoders) != 1:
        raise ValueError('One original Gemma4 text decoder required')
    decoder, = decoders
    if (len(decoder.layers) != 35 or decoder.config.num_kv_shared_layers != 20
            or [i for i, layer in enumerate(decoder.layers)
                if layer.self_attn.is_kv_shared_layer] != list(range(15, 35))):
        raise ValueError('Original 35-layer E2B shared-KV layout required')
    state = dict(enabled=False, start=None, calls=0, restored=False)

    def select(layer, args, kwargs):
        if not state['enabled']:
            return args, kwargs
        positions = kwargs['position_ids']
        full = positions.shape[-1]
        if prefill and full == 1:
            return args, kwargs
        start = full - 1 if prefill else state['start']
        invalid_mode = (layer.training or torch.is_grad_enabled()) if prefill else (
            not layer.training or kwargs.get('past_key_values') is not None)
        if invalid_mode or type(start) is not int or start <= 0:
            raise ValueError('Completion-only training or last-position inference prefill required')
        batches = (1, 2) if prefill else (1,)
        if not 0 < start < full or positions.shape[0] not in batches:
            raise ValueError('Nonempty prompt and supported suffix batch required')
        args, kwargs = list(args), dict(kwargs)
        hidden = args[0] if args else kwargs['hidden_states']
        if (hidden.shape[0] not in batches or positions.shape[0] not in (1, hidden.shape[0])
                or hidden.shape[1] not in (full, full - start)):
            raise ValueError('Original full sequence or selected suffix required')
        if hidden.shape[1] == full:
            hidden = hidden[:, start:]
        if args:
            args[0] = hidden
        else:
            kwargs['hidden_states'] = hidden
        per_layer = args[1] if len(args) > 1 else kwargs.get('per_layer_input')
        if per_layer is not None:
            if per_layer.shape[1] != full:
                raise ValueError('Original full per-layer inputs required')
            if len(args) > 1:
                args[1] = per_layer[:, start:]
            else:
                kwargs['per_layer_input'] = per_layer[:, start:]
        kwargs['position_ids'] = positions[:, start:]
        kwargs['position_embeddings'] = tuple(x[:, start:] for x in kwargs['position_embeddings'])
        mask = kwargs.get('attention_mask')
        if mask is None:
            # Non-square causal attention must use the original query offset.
            query = torch.arange(start, full, device=hidden.device)[:, None]
            keys = kwargs['shared_kv_states'][layer.self_attn.layer_type][0]
            # Static global caches include unused capacity beyond the prompt.
            key = torch.arange(keys.shape[-2], device=hidden.device)[None, :]
            mask = key <= query
            if layer.self_attn.is_sliding:
                mask = mask & (query - key < layer.self_attn.sliding_window)
            # An additive mask has the same meaning for eager and SDPA backends.
            mask = torch.zeros_like(mask, dtype=hidden.dtype).masked_fill(
                ~mask, torch.finfo(hidden.dtype).min)[None, None]
        elif mask.shape[-2] == full:
            mask = mask[..., start:, :]
        elif mask.shape[-2] != 1:
            raise ValueError('Original full-query attention mask required')
        kwargs['attention_mask'] = mask
        state['calls'] += 1
        return tuple(args), kwargs

    hooks = [layer.register_forward_pre_hook(select, with_kwargs=True)
             for layer in decoder.layers[15:]]

    def restore():
        for hook in hooks:
            hook.remove()
        state['enabled'] = False
        state['restored'] = True

    return state, restore
