"""Preserve native chunk arithmetic while bounding inference output storage."""


def chunk_output(torch, inputs, original, part_forward, dim, chunk=1024, before_output=None,reuse_input=False):
    if torch.is_grad_enabled() or inputs.shape[dim] <= chunk:
        return original(inputs)
    parts = inputs.split(chunk, dim=dim)
    first = part_forward(parts[0])
    shape = list(first.shape)
    shape[dim] = inputs.shape[dim]
    if before_output is not None:
        before_output()
    if reuse_input and (shape!=list(inputs.shape) or first.dtype!=inputs.dtype):
        raise ValueError('Query norm reuse requires unchanged shape and dtype')
    output = inputs if reuse_input else torch.empty(shape, device=first.device, dtype=first.dtype)
    output.narrow(dim, 0, first.shape[dim]).copy_(first)
    start = first.shape[dim]
    del first
    for part in parts[1:]:
        value = part_forward(part)
        output.narrow(dim, start, value.shape[dim]).copy_(value)
        start += value.shape[dim]
        del value
    return output


def install(torch, policy, audit):
    from qat_actor_eager_native_norm_forward_v2 import eager_norm_fixed
    from qat_actor_native_marlin_linear_v4 import clear_native_marlin_gpu_cache
    saved, gates = [], {}
    audit['qat_norm_native_cache_releases'] = 0
    def release():
        clear_native_marlin_gpu_cache()
        audit['qat_norm_native_cache_releases'] += 1
    for module in policy.modules():
        if type(module).__name__ == 'RecomputedLoRA':
            def part(value, module=module):
                return module._original_forward(module, value)
            key = 'projection-' + str(tuple(module.base_layer.weight.shape))
            dim = -2
            before_output = None
            reuse_input = False
        elif hasattr(module, '_actor_eager_norm_stem'):
            def part(value, module=module):
                return eager_norm_fixed(value, module.weight if module.with_scale else None,
                                        module._actor_eager_norm_stem, module.eps)
            key = 'norm-' + str(module._actor_eager_norm_stem)
            dim = 1
            before_output = release
            # Gemma attention retires its fresh Q projection after q_norm;
            # K/V may alias, so only the independent query allocation is reused.
            reuse_input = module._actor_eager_norm_stem.endswith('.self_attn.q_norm')
        else:
            continue
        original = module.forward
        def routed(inputs, original=original, part=part, dim=dim, key=key, before_output=before_output,reuse_input=reuse_input):
            if not torch.is_grad_enabled() and inputs.shape[dim] > 1024 and key not in gates:
                # Actual represented inputs and original unsharded weights.
                probe = inputs.narrow(dim, 0, min(2049, inputs.shape[dim]))
                native = original(probe)
                candidate = chunk_output(torch, probe.clone() if reuse_input else probe, original, part, dim,
                                         before_output=before_output,reuse_input=reuse_input)
                exact = torch.equal(native, candidate)
                gates[key] = dict(represented_output_exact=exact, tokens=probe.shape[dim],
                                  inference_only=True, arithmetic_changed=False)
                audit['qat_concat_placement_gates'] = dict(gates)
                if not exact:
                    raise ValueError('Native chunk output placement changed values: ' + key)
            return chunk_output(torch, inputs, original, part, dim, before_output=before_output,reuse_input=reuse_input)
        saved.append((module, original))
        module.forward = routed
    audit['qat_concat_inference_modules'] = len(saved)
    if not saved:
        raise ValueError('Original QAT chunk modules were not found')
    def restore():
        for module, original in saved:
            module.forward = original
    return restore
