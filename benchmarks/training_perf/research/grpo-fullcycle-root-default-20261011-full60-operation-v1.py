"""Default-off actual32768 full60 screen of the complete-group autograd Function.

No framework import, bootstrap, process launch or admission. Root supplies the
fresh ignored-LoRA policy, original owner/transport and admitted native32K math.
"""
from collections import UserDict
from types import MethodType


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run(torch, scheduler, policy, function, transport, weights, hidden, incoming,
        position_ids, mask_mapping, *, enabled=False):
    require(enabled is True and torch.is_grad_enabled()
            and weights.cursor.windows == tuple(('forward', s) for s in range(0, 60, 4)) + tuple(('backward', s) for s in reversed(range(0, 60, 4))),
            'Default-off fresh exact full60 first-order native operation')
    rows = scheduler.trainable_rows(policy, torch)
    require(all(p.grad is None for _, p, _ in rows), 'Fresh original220 gradient slots')
    model = policy.text_model; config = model.config
    require(config.num_hidden_layers == 60 and config.num_kv_shared_layers == 0
            and config.hidden_size_per_layer_input == 0 and model.training,
            'Original60/no-cross-layer-KV/no-PLE native training model')
    require(hidden.device.type == 'cuda' and hidden.dtype == incoming.dtype == torch.bfloat16
            and incoming.device == hidden.device and hidden.requires_grad
            and not incoming.requires_grad and hidden.grad is None
            and tuple(hidden.shape) == tuple(incoming.shape) == (1, 32768, 5376),
            'Actual full32768 BF16 input and incoming; no short or padded stand-in')
    require(tuple(position_ids.shape) == (1, 32768) and position_ids.device == hidden.device
            and torch.equal(position_ids, torch.arange(32768, device=hidden.device).unsqueeze(0))
            and set(mask_mapping) == {'full_attention', 'sliding_attention'},
            'Exact original positions0..32767 and original full/local masks')
    require(len(policy._get_fsdp_state()._state_ctx.all_states) == 61,
            'Actual native root and60 layer FSDP states already initialized')
    root_forward = getattr(policy, '_group32k_operation', None)
    require(callable(root_forward) and getattr(root_forward, '__self__', None) is policy
            and hasattr(root_forward.__func__, '__wrapped__'),
            'Root must install diagnostic method with public register_fsdp_forward_method')
    selected = tuple(p for _, p, layer in rows)
    require(len(selected) == 220 and all(layer.gradient_checkpointing
            and type(layer.mlp).__name__ == 'RecomputedMLP'
            and 'forward' not in layer.mlp.__dict__ and not hasattr(layer.mlp, '_gate_up_base_cache')
            for layer in model.layers), 'Original220 LoRA tensors and nested native checkpoints')
    shared = UserDict()
    embeddings = {kind: model.rotary_emb(hidden, position_ids, kind) for kind in model.unique_layer_types}
    checkpoint = scheduler.checkpoint_function(torch, weights, policy, starts=tuple(range(0, 60, 4)), enabled=True)
    restores = []

    def run_group(value, start):
        for index in range(start, start + 4):
            kind = config.layer_types[index]
            value = model.layers[index](value, None, shared_kv_states=shared,
                position_embeddings=embeddings[kind], attention_mask=mask_mapping[kind],
                position_ids=position_ids, past_key_values=None)
        return value

    def group_call(value):
        for start in range(0, 60, 4):
            value = checkpoint(run_group, value, start, use_reentrant=False, early_stop=False)
        return value

    try:
        for index in range(60):
            layer = model.layers[index]
            had, old, original = 'forward' in layer.__dict__, layer.__dict__.get('forward'), layer.forward
            def layer_forward(_layer, *args, _index=index, _original=original, **kwargs):
                weights.enter_layer(_index)
                return _original(*args, **kwargs)
            replacement = MethodType(layer_forward, layer)
            restores.append((layer, had, old, replacement)); layer.forward = replacement
        with transport.binding(function, weights):
            output = root_forward(group_call, hidden)
            torch.autograd.backward(output, incoming)
            result = checkpoint.complete(backward=True)
        require(hidden.grad is not None and hidden.grad.device == hidden.device
                and all(p.grad is not None for p in selected)
                , 'Actual input and all220 original parameter gradients')
        def finite(value):
            return all(bool(torch.isfinite(part).all()) for part in value.reshape(-1).split(1024 * 1024))
        require(finite(output) and finite(hidden.grad) and all(finite(p.grad) for p in selected),
                'Finite native forward, input VJP and all14 original LoRA gradients')
        require(policy._group32k_operation is root_forward, 'Owned public native root method identity')
        result.update(schema='grpo_full60_decoder_native32768_operation_v1', passed=True,
            actual_tokens=32768, native_trainable_parameter_slots=220,
            native_VJPs=dict(weights.cursor.vjp_counts), raw_collectives=list(transport.collectives),
            allocator_peak_allocated=torch.cuda.max_memory_allocated(hidden.device),
            allocator_peak_reserved=torch.cuda.max_memory_reserved(hidden.device),
            full_training_bound=False, numerical_qualified=False, quality_qualified=False,
            optimizer_steps=0, complete_cycles=0)
        return result
    except BaseException as error:
        weights.failed = weights.cursor.failed = True
        transport.retain_after_failure(error)
        raise
    finally:
        if not transport.failed:
            for layer, had, old, replacement in reversed(restores):
                require(layer.__dict__.get('forward') is replacement, 'Exact owned decoder method restoration')
                if had: layer.forward = old
                else: del layer.forward


if __name__ == '__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"actual_native_operation_qualified":false}')
