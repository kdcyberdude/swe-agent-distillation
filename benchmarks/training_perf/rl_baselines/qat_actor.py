"""Inference replica: native packed base, represented norms/LoRA from FSDP."""


def refresh(torch, policy, actor, device):
    source = dict(policy.named_parameters())
    packed = {name+'.weight' for name, module in actor.named_modules()
              if hasattr(module, '_actor_native_marlin_spec')}
    copied = 0
    for name, target in list(actor.named_parameters()):
        if name in packed:
            if not target.is_meta or target.requires_grad:
                raise ValueError('Inference packed base must remain frozen/meta')
            continue
        value = source[name].detach().to(device)
        if hasattr(value, 'full_tensor'):
            value = value.full_tensor()
        parent, leaf = name.rsplit('.', 1)
        actor.get_submodule(parent).register_parameter(leaf, torch.nn.Parameter(value, requires_grad=False))
        copied += value.numel()*value.element_size()
    # The frozen input embedding and output head retain their native tie.
    actor.lm_head.weight = actor.text_model.embed_tokens.weight
    buffers = dict(policy.named_buffers())
    for name, _ in list(actor.named_buffers()):
        parent, leaf = name.rsplit('.', 1)
        module = actor.get_submodule(parent)
        module.register_buffer(leaf, buffers[name].detach().to(device),
            persistent=leaf not in module._non_persistent_buffers_set)
    actor.eval()
    if any(p.requires_grad for p in actor.parameters()):
        raise ValueError('Inference replica must have no trainable parameters')
    if any(p.is_meta for name, p in actor.named_parameters() if name not in packed):
        raise ValueError('Nonpacked inference state left on meta')
    return dict(native_packed_meta_parameters=len(packed), represented_bytes=copied,
                frozen_base_dense_gathers=0, arithmetic_changed=False)


def k_references(policy):
    """Two represented BF16 operands for the existing K projection FP64 gate."""
    weights = {}
    for name, module in policy.named_modules():
        if name.endswith('.self_attn.k_proj'):
            key = str(tuple(module.weight.shape))
            if key not in weights:
                value = module.weight.detach().to('cuda')
                weights[key] = value.full_tensor() if hasattr(value, 'full_tensor') else value
    if len(weights) != 2:
        raise ValueError('Expected native local/global K projection shapes')
    return weights
