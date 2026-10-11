"""Default-off actor-local LoRA reload; transport and quiescence belong to root."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reload_adapter(*, tensors, expected_shapes, peft_helper, manager, model_class,
                   adapter_id, prior_id, epoch, device, dtype, boundary,
                   source_lease_guard, synchronize, publish, fail_closed,
                   weights_mapper=None, enabled=False):
    """One fresh adapter at a locked, complete-GRPO-group boundary.

    boundary(epoch) must hold admission closed until this function exits.
    fail_closed(error) must leave requests disabled after ANY mutation failure;
    installed activation updates slot metadata before all layer copies complete.
    No rollback or cross-process transport is claimed.
    """
    require(enabled is True, 'Adapter reload is default off')
    require(type(adapter_id) is int and adapter_id > 0 and adapter_id != prior_id,
            'Fresh positive adapter ID')
    require(str(device).startswith('cuda') and tensors and set(tensors) == set(expected_shapes),
            'Exact canonical actor-local GPU tensor names')
    require(peft_helper.r == 32 and peft_helper.lora_alpha == 64
            and peft_helper.vllm_lora_scaling_factor == 2,
            'Original rank32 alpha64 scaling; no prescaling')
    pairs = {}
    for name, value in tensors.items():
        suffix = next((s for s in ('.lora_A.weight', '.lora_B.weight') if name.endswith(s)), None)
        require(suffix is not None and name.startswith('base_model.model.'), 'Canonical PEFT names')
        pairs.setdefault(name[:-len(suffix)], set()).add(suffix)
        require(value.is_cuda and str(value.device) == str(device) and value.dtype == dtype
                and tuple(value.shape) == tuple(expected_shapes[name]) and value.ndim == 2,
                'Exact actor-local dtype/device/shape')
        require(value.shape[0 if suffix == '.lora_A.weight' else 1] == 32,
                'Original LoRA rank dimension')
    require(all(len(parts) == 2 for parts in pairs.values()), 'Complete original A/B pairs')
    with boundary(epoch) as witness:
        require(witness == dict(epoch=epoch, complete_group=True, outstanding_requests=0,
                               outstanding_KV=0, outstanding_graph_epochs=0,
                               admission_closed=True), 'Locked quiescent complete-group epoch')
        source_lease_guard(epoch, manager, model_class, expected_shapes)
        require(manager.get_adapter(adapter_id) is None, 'Never overwrite an existing adapter ID')
        # .to() in from_lora_tensors may return its input, and optimize() scales
        # B in place. Clone every tensor on the owning GPU before constructing.
        owned = {name: value.detach().clone() for name, value in tensors.items()}
        require(all(owned[n].data_ptr() != tensors[n].data_ptr() for n in tensors),
                'Reload owns distinct GPU storage')
        mutated = False
        try:
            model = model_class.from_lora_tensors(adapter_id, owned, peft_helper,
                device=str(device), dtype=dtype, weights_mapper=weights_mapper)
            source_lease_guard(epoch, manager, model_class, expected_shapes)
            mutated = True
            require(manager.add_adapter(model) is True, 'Fresh adapter registered')
            require(manager.activate_adapter(adapter_id) is True, 'Fresh adapter activated')
            synchronize()  # Actor-local copies complete before publication/retirement.
            source_lease_guard(epoch, manager, model_class, expected_shapes)
            publish(epoch, adapter_id)
            if prior_id is not None:
                require(manager.remove_adapter(prior_id) is True, 'Prior adapter retired after publication')
            return dict(epoch=epoch, adapter_id=adapter_id, canonical_pairs=len(pairs),
                        alpha=64, rank=32, transport_proven=False, TP2_slicing_proven=False)
        except BaseException as error:
            if mutated:
                fail_closed(error)
            raise


if __name__ == '__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
