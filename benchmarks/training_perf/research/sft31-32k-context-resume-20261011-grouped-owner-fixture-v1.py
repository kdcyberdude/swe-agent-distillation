"""Runnable caller-bound group56..59 operation; no model/bootstrap/GPU imports.

A root-created fresh original RawOwner, genuine policy/FSDP weights and native
32K attention binding are mandatory. This is not a full-training entry point.
"""
from collections import UserDict
from contextlib import nullcontext
from types import MethodType


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run(torch, checkpoint, policy, function, transport, weights, hidden, incoming,
        position_ids, mask_mapping, *, enabled=False):
    require(enabled is True and weights.cursor.windows == (('forward', 56), ('backward', 56)),
            'Default-off exact mixed last-group operation')
    model = policy.text_model; config = model.config
    require(config.num_hidden_layers == 60 and config.num_kv_shared_layers == 0
            and config.hidden_size_per_layer_input == 0 and model.training,
            'Native60/no-cross-layer-KV/no-PLE training model')
    require(hidden.dtype == incoming.dtype == torch.bfloat16 and hidden.is_cuda
            and incoming.device == hidden.device and tuple(hidden.shape) == tuple(incoming.shape) == (1, 32768, 5376)
            and hidden.requires_grad and not incoming.requires_grad,
            'Actual full32768 BF16 hidden/incoming-gradient operation; no padding or short tensor stand-in')
    require(tuple(position_ids.shape) == (1, 32768) and position_ids.device == hidden.device
            and torch.equal(position_ids, torch.arange(32768, device=hidden.device).unsqueeze(0)),
            'Original absolute positions0..32767')
    require(set(mask_mapping) == {'full_attention', 'sliding_attention'}, 'Exact native full/local mask mapping')
    require(len(policy._get_fsdp_state()._state_ctx.all_states) == 61,
            'Genuine root and60 layer FSDP states initialized by native setup')
    shared = UserDict()
    embeddings = {kind: model.rotary_emb(hidden, position_ids, kind) for kind in model.unique_layer_types}
    selected = list(model.layers[56:60])
    require(all(layer.gradient_checkpointing for layer in selected), 'Retained original inner layer checkpoints')
    require(all(type(layer.mlp).__name__ == 'RecomputedMLP' and 'forward' not in layer.mlp.__dict__
                and not hasattr(layer.mlp, '_gate_up_base_cache') for layer in selected),
            'Exact original nested MLP; no bypass/cache instance method installed')
    restores = []
    def group_forward(value):
        for index in range(56, 60):
            kind = config.layer_types[index]
            value = model.layers[index](value, None, shared_kv_states=shared,
                position_embeddings=embeddings[kind], attention_mask=mask_mapping[kind],
                position_ids=position_ids, past_key_values=None)
        return value
    with transport.binding(function, weights):
        try:
            for index in range(56, 60):
                layer = model.layers[index]
                had, old, original = 'forward' in layer.__dict__, layer.__dict__.get('forward'), layer.forward
                def forward(_layer, *args, _index=index, _original=original, **kwargs):
                    weights.enter_layer(_index)
                    return _original(*args, **kwargs)
                replacement = MethodType(forward, layer)
                restores.append((layer, had, old, replacement)); layer.forward = replacement
            weights.begin('forward', 56)
            output = checkpoint(group_forward, hidden, use_reentrant=False, early_stop=False,
                context_fn=lambda: (nullcontext(), weights.recompute()))
            weights.retire()  # Forward contexts retain only spec/generation, not raw weights.
            weights.begin('backward', 56)
            # Complete native autograd and all parameter gradients, not only a
            # hidden-input autograd.grad shortcut that skips trainable gradients.
            torch.autograd.backward(output, incoming)
            weights.backward_complete()
            weights.retire()
            require(weights.cursor.index == 2 and all(weights.cursor.vjp_counts.values()), 'Both complete owned windows')
            require(hidden.grad is not None and hidden.grad.is_cuda, 'Actual complete hidden VJP')
            local_parameters = [p for layer in selected for p in layer.parameters() if p.requires_grad]
            require(local_parameters and all(p.grad is not None for p in local_parameters),
                    'All actual group trainable gradients produced')
            def finite(value):
                local = value.to_local() if hasattr(value, 'to_local') else value
                return all(bool(torch.isfinite(part).all().item()) for part in local.reshape(-1).split(1024 * 1024))
            require(finite(hidden.grad) and all(finite(p.grad) for p in local_parameters), 'Finite genuine group gradients')
            return dict(schema='group56_59_actual32768_owned_operation_v1', passed=True,
                raw_collectives=transport.collectives, native_VJPs=weights.cursor.vjp_counts,
                allocator_peak_allocated=torch.cuda.max_memory_allocated(hidden.device),
                allocator_peak_reserved=torch.cuda.max_memory_reserved(hidden.device),
                hidden_tokens=32768, group=[56, 57, 58, 59], native_UserDict=True,
                full_training_bound=False, numerical_qualified=False, quality_qualified=False,
                performance_promoted=False, frozen_weight_host_reload=False,
                source_scope='Actual caller-provided original weights/FSDP/attention; no bootstrap supplied here')
        except BaseException as error:
            weights.failed = weights.cursor.failed = True
            transport.retain_after_failure(error)
            raise
        finally:
            if not transport.failed:
                for layer, had, old, replacement in reversed(restores):
                    require(layer.__dict__.get('forward') is replacement, 'Owned decoder wrapper identity')
                    if had: layer.forward = old
                    else: del layer.forward
            # On a failed CUDA/communication join retain the actual graph and all
            # bindings until root's bounded process teardown, not an unsafe reuse.


if __name__ == '__main__':
    print('{"default_off":true,"GPU_calls":0,"requires_native_caller_bootstrap":true}')
