"""Default-off max_loras1 bridge; prior CUDA object retained until publication.

Derived narrowly from frozen bridge-v1; no old adapter slot rollback is safe.
"""

FAILED_RELOADS = []

def require(condition, message):
    if not condition:
        raise ValueError(message)


def reload_adapter(*, tensors, expected_shapes, peft_helper, manager, model_class,
                   adapter_id, prior_id, epoch, device, dtype, boundary,
                   source_lease_guard, synchronize, publish, fail_closed,
                   weights_mapper=None, adapter_version=None, enabled=False):
    """Single-slot fresh adapter at a locked, complete-GRPO-group boundary.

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
    require(adapter_version is not None, 'Explicit actor-local snapshot version')
    with boundary(epoch) as witness:
        require(witness == dict(epoch=epoch, complete_group=True, outstanding_requests=0,
                               outstanding_KV=0, outstanding_graph_epochs=0,
                               admission_closed=True), 'Locked quiescent complete-group epoch')
        def guarded_version():
            proof = source_lease_guard(epoch, manager, model_class, expected_shapes)
            require(proof == dict(epoch=epoch, adapter_version=adapter_version,
                source_lease_verified=True, donor_writes_disabled=True,
                asynchronous_optimizer_writers=0, graph_epoch_drained=True),
                'Exact snapshot/source/lease version; no asynchronous optimizer writer')
        guarded_version()
        require(manager.lora_slots == manager.adapter_slots == 1 and manager.capacity >= 1,
                'Actual installed single active LoRA slot')
        require(set(manager.list_adapters()) == ({prior_id} if prior_id is not None else set()),
                'Only current epoch registered; no hidden eviction target')
        require(manager.lora_index_to_id == [prior_id], 'Only current active slot')
        prior = manager.get_adapter(prior_id) if prior_id is not None else None
        require(prior_id is None or prior is not None, 'Retain actual prior LoRAModel object')
        if prior is not None:
            for weights in prior.loras.values():
                for value in (weights.lora_a, weights.lora_b):
                    for tensor in value if isinstance(value, list) else [value]:
                        require(tensor is None or tensor.is_cuda, 'Prior adapter stays actor-local CUDA')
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
            guarded_version()  # Before destroying the old active slot.
            mutated = True
            if prior_id is not None:
                require(manager.remove_adapter(prior_id) is True, 'Quiescent prior slot retired')
            require(manager.lora_index_to_id == [None], 'Single slot free before fresh activation')
            require(manager.add_adapter(model) is True, 'Fresh adapter registered')
            require(manager.activate_adapter(adapter_id) is True, 'Fresh adapter activated')
            synchronize()  # Actor-local copies complete before publication/retirement.
            guarded_version()
            require(manager.lora_index_to_id == [adapter_id], 'Fresh actual slot identity')
            publish(epoch, adapter_id)
            # prior is retained locally until copies and publication complete;
            # old requests are permanently forbidden after this epoch switch.
            return dict(epoch=epoch, adapter_id=adapter_id, canonical_pairs=len(pairs),
                        alpha=64, rank=32, single_slot=True, adapter_version=adapter_version, transport_proven=False, TP2_slicing_proven=False)
        except BaseException as error:
            if mutated:
                FAILED_RELOADS.append(dict(prior=prior, manager=manager,
                                           owned=owned, model=model, error=error))
                fail_closed(error)
            raise
