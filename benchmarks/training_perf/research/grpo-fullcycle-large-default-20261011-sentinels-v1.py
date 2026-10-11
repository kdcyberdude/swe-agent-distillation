"""Concrete GPU-only represented frozen sentinels; imports no framework.

Checks the exact original three logical rank-local sentinel spans. Retained
samples stay on CUDA and compare uint16 bits; no weight bytes are copied to CPU.
The typed resident witness replaces legacy CPU SHA strings in this new scope.
"""

SAMPLES = ('text_model.layers.0.self_attn.q_proj.base_layer.weight',
           'text_model.layers.58.self_attn.v_proj.base_layer.weight',
           'text_model.layers.59.input_layernorm.weight')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identity(value):
    return (tuple(value.shape), tuple(value.stride()), value.storage_offset(),
            value.dtype, str(value.device), value.data_ptr(), value._version)


def spans(numel):
    require(type(numel) is int and numel > 0, 'Original nonempty logical rank-local sentinel')
    return tuple((i, min(4096, numel-i)) for i in sorted({0, numel // 2, numel - 1}))


def sampled_weight(torch, packed, scales, shape, rank):
    """Original FSDP Shard(0) sentinel values without a full dense projection."""
    n, k = shape
    require(rank in range(6) and packed.device.type == 'cuda'
            and scales.device == packed.device and packed.dtype == torch.int32
            and scales.dtype == torch.bfloat16 and tuple(packed.shape) == (n, k // 8)
            and tuple(scales.shape) == (n, k // 32), 'Original CUDA CT group32 state')
    rows = (n + 5) // 6
    first = rank * rows; count = max(0, min(rows, n-first))
    pieces = []
    for offset, length in spans(count*k):
        index = torch.arange(offset, offset+length, dtype=torch.long, device=packed.device)
        row, column = first + index // k, index % k
        integers = ((packed[row, column // 8] >> (4 * (column % 8))) & 15) - 8
        pieces.append(integers.to(torch.bfloat16) * scales[row, column // 32])
    return torch.cat(pieces).contiguous()


def build(torch, dist, policy, owner, binding, layout, canonical, raw_group,
          *, allocator_cap_bytes, enabled=False):
    """Return the concrete original-reader replacement for learner.bind.

    Use only at quiescent pre-audit/post-backward/post-step checks. The original
    raw collective group and all60 immutable canonical shards must be resident.
    Temporary gathers are serialized on the admitted stream and included in
    cycle cost. No GroupWeights cursor is consumed by these diagnostic gathers.
    """
    require(enabled is True and dist.get_world_size(raw_group) == 6
            and len(binding.entries) == 410 and owner.active
            and set(canonical) == set(layout) == set(range(60))
            and 0 < allocator_cap_bytes <= 22 * 2**30, 'Default-off original all-six resident sentinel scope')
    rank = dist.get_rank(raw_group)
    specs = {name + '.weight': module._actor_native_marlin_spec
             for module, _, _, name in binding.entries}
    require(all(name in specs for name in SAMPLES[:2]), 'Exact removed original Q/V sentinels')
    baselines = {}; stamps = {}

    def collect(name):
        spec = specs[name]; owner.validate(spec)
        layer = spec['layer']; item = layout[layer]
        shard, stamp = canonical[layer]
        require(identity(shard) == stamp and shard.device == owner.device
                and shard.dtype == torch.uint8 and shard.numel() == item['shard_bytes'],
                'Immutable resident canonical sentinel source')
        require(item['bytes'] <= 512 * 2**20
                and torch.cuda.memory_reserved(owner.device) + item['bytes'] <= allocator_cap_bytes,
                'Bounded temporary sentinel gather within root allocator envelope')
        gathered = torch.empty(item['bytes'], dtype=torch.uint8, device=owner.device)
        dist.all_gather_into_tensor(gathered, shard, group=raw_group, async_op=False)
        torch.cuda.synchronize(owner.device)
        require(torch.equal(gathered.narrow(0, rank*item['shard_bytes'], item['shard_bytes']), shard)
                and identity(shard) == stamp, 'Actual gathered own shard matches canonical input')
        entry = next(e for e in item['entries'] if e['key'] == (spec['path'], spec['stem']))
        n, k = entry['shape']
        packed = gathered.narrow(0, entry['qoffset'], entry['qbytes']).view(torch.int32).reshape(n, k // 8)
        scales = gathered.narrow(0, entry['soffset'], entry['sbytes']).view(torch.bfloat16).reshape(n, k // 32)
        samples = sampled_weight(torch, packed, scales, (n, k), rank)
        torch.cuda.synchronize(owner.device)
        require(torch.cuda.max_memory_allocated(owner.device) <= allocator_cap_bytes
                and torch.cuda.max_memory_reserved(owner.device) <= allocator_cap_bytes,
                'Live/reserved allocator peak remains within root cap')
        return samples  # Own CUDA output; no raw-buffer view escapes.

    def fingerprints(target):
        require(target is policy, 'Exact resident sentinel policy')
        require(all(identity(value) == stamp for value, stamp in canonical.values()),
                'All60 immutable canonical shards unchanged before sentinel gather')
        values = {name: collect(name) for name in SAMPLES[:2]}
        norm = dict(policy.named_parameters())[SAMPLES[2]]
        require(hasattr(norm, 'to_local'), 'Original frozen norm Shard(0) state must be quiescent')
        norm = norm.to_local()
        require(norm.device == owner.device and norm.dtype == torch.bfloat16,
                'Original rank-local BF16 norm sentinel')
        flat = norm.reshape(-1)
        values[SAMPLES[2]] = torch.cat([flat.narrow(0, i, length) for i, length in spans(flat.numel())]).contiguous()
        for name, value in values.items():
            require(bool(torch.isfinite(value).all()), 'Finite original represented sentinel')
            if name not in baselines:
                baselines[name] = value.clone()
                stamps[name] = identity(baselines[name])
            require(identity(baselines[name]) == stamps[name]
                    and torch.equal(value.view(torch.uint16), baselines[name].view(torch.uint16)),
                    'Original represented frozen sentinel bits changed: ' + name)
        require(all(identity(value) == stamp for value, stamp in canonical.values()),
                'All60 immutable canonical shards unchanged after sentinel checks')
        return {name: 'resident-original-sentinel-v1:' + repr(stamps[name]) for name in SAMPLES}

    return fingerprints


if __name__ == '__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"CPU_weight_bytes":0}')
