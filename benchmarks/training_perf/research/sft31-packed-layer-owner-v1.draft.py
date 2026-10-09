"""Default-off transport adapter for the sealed actual two-layer owner only.

The immutable ignored BF16 DTensors, native forward/VJP, saved slots, hooks,
release, and checkpoint ordering stay owned by the original draft. Only acquire
materializes current-layer weights from original-axis q4/scales instead of BF16.
"""
import hashlib
import math
from types import MethodType

WORLD = 6
MAX_PACKED_LAYER_BYTES = 300386016
MAX_RESIDENT_LOCAL_BYTES = 94968720


def packed_descriptors(entries):
    rows, offset = [], 0
    for stem, module, _ in entries:
        n, k = map(int, module.weight.shape)
        assert k % 32 == 0
        padded = math.ceil(n / WORLD)
        q_bytes, s_bytes = padded * (k // 8) * 4, padded * (k // 32) * 2
        assert offset % 4 == q_bytes % 4 == s_bytes % 4 == 0
        rows.append({'stem': stem, 'n': n, 'k': k, 'padded_rows': padded,
                     'offset': offset, 'q_bytes': q_bytes, 's_bytes': s_bytes})
        offset += q_bytes + s_bytes
    assert WORLD * offset <= MAX_PACKED_LAYER_BYTES
    return rows, offset


def pack_local_cpu(reader, descriptors, rank):
    import torch
    pieces = []
    for row in descriptors:
        n, k, width = row['n'], row['k'], row['padded_rows']
        first, last = rank * width, min(n, (rank + 1) * width)
        count = max(0, last - first)
        q = torch.zeros((width, k // 8), dtype=torch.int32)
        scales = torch.zeros((width, k // 32), dtype=torch.bfloat16)
        if count:
            q[:count].copy_(reader.get_slice(row['stem'] + '.weight_packed')[first:last])
            scales[:count].copy_(reader.get_slice(row['stem'] + '.weight_scale')[first:last])
        pieces.extend((q.view(torch.uint8).flatten(), scales.view(torch.uint8).flatten()))
    return torch.cat(pieces)


def unpack_projection_packed(gathered, row, local_bytes):
    import torch
    rank_major = gathered.view(WORLD, local_bytes)
    first, q_bytes, s_bytes = row['offset'], row['q_bytes'], row['s_bytes']
    q = rank_major[:, first:first + q_bytes].contiguous().view(torch.int32)
    scales = rank_major[:, first + q_bytes:first + q_bytes + s_bytes].contiguous().view(torch.bfloat16)
    return (q.view(WORLD * row['padded_rows'], row['k'] // 8)[:row['n']].contiguous(),
            scales.view(WORLD * row['padded_rows'], row['k'] // 32)[:row['n']].contiguous())


def digest(value):
    import torch
    cpu = value.detach().cpu().contiguous()
    return hashlib.sha256(memoryview(cpu.view(torch.uint8).numpy()).cast('B')).hexdigest()


def validate_entry(owner, layer):
    import torch
    assert torch.cuda.current_stream().cuda_stream == owner.compute_stream
    assert owner.phase == 'training' and owner.cursor < len(owner.expected)
    assert owner.expected[owner.cursor] == layer, 'No collective at a per-chunk/replay-dependent entry'
    for _, module, version in owner.entries[layer]:
        assert module.weight._version == version and not module.weight.requires_grad
        assert module.weight.dtype == torch.bfloat16 and module.weight.device == owner.device


def install_transport(owner, events, checkpoint, expected_weight_sha256, decode_weight):
    """Explicit admitted candidate only; does not change the original owner class."""
    import torch
    import torch.distributed as dist
    from safetensors import safe_open
    assert owner.phase == 'idle' and owner.current is None and not owner.full
    assert owner.device == torch.device('cuda', torch.cuda.current_device())
    assert set(owner.entries) == {4, 5} and [len(owner.entries[i]) for i in (4, 5)] == [7, 6]
    assert {stem for entries in owner.entries.values() for stem, _, _ in entries} == set(expected_weight_sha256)
    rank = dist.get_rank()
    assert dist.get_world_size() == WORLD
    resident, descriptors, versions = {}, {}, {}
    with safe_open(checkpoint, framework='pt', device='cpu') as reader:
        for layer, entries in owner.entries.items():
            rows, local_bytes = packed_descriptors(entries)
            descriptors[layer] = (rows, local_bytes)
            for row in rows:
                assert reader.get_slice(row['stem'] + '.weight_packed').get_shape() == [row['n'], row['k'] // 8]
                assert reader.get_slice(row['stem'] + '.weight_scale').get_shape() == [row['n'], row['k'] // 32]
            local = pack_local_cpu(reader, rows, rank).to(owner.device)
            assert local.numel() == local_bytes and not local.requires_grad
            resident[layer], versions[layer] = local, local._version
    assert sum(t.numel() for t in resident.values()) == MAX_RESIDENT_LOCAL_BYTES
    transport = {'resident_local_bytes': MAX_RESIDENT_LOCAL_BYTES,
        'original_ignored_dense_local_bytes': sum(module.weight.to_local().numel() * 2
            for entries in owner.entries.values() for _, module, _ in entries),
        'gathers': [], 'released': False, 'represented_weight_sha256': expected_weight_sha256}

    def acquire(self, layer):
        validate_entry(self, layer)
        events.append({'event': 'owner_acquire', 'layer': layer, 'cursor': self.cursor})
        self.release()  # Original alias/lifetime checks execute before the new gather.
        rows, local_bytes = descriptors[layer]
        local = resident[layer]
        assert local._version == versions[layer] and local.device == self.device
        assert local.dtype == torch.uint8 and local.is_contiguous() and local.numel() == local_bytes
        gathered = local.new_empty(WORLD * local_bytes)
        dist.all_gather_into_tensor(gathered, local)  # ONE layer-entry weight-data collective.
        full, checks = {}, {}
        for row in rows:
            q, scales = unpack_projection_packed(gathered, row, local_bytes)
            value = decode_weight(q, scales)
            actual = digest(value)
            assert actual == expected_weight_sha256[row['stem']], 'Original represented BF16 bytes changed'
            full[row['stem']] = value
            checks[row['stem']] = actual
            del q, scales, value
        del gathered
        self.full, self.current = full, layer
        self.cursor += 1
        observation = {'layer': layer, 'logical_gather_output_bytes': WORLD * local_bytes,
            'retained_dense_bytes': sum(t.numel() * t.element_size() for t in full.values()),
            'weight_data_collectives': 1, 'represented_weight_sha256': checks,
            'resident_local_packed_bytes': MAX_RESIDENT_LOCAL_BYTES}
        self.observations.append(observation)
        transport['gathers'].append(observation)

    owner.acquire = MethodType(acquire, owner)
    owner.packed_transport = transport

    def close():
        import weakref
        assert owner.phase == 'idle' and owner.current is None and not owner.full
        refs = [weakref.ref(value) for value in resident.values()]
        resident.clear()
        assert all(ref() is None for ref in refs), 'Resident q/scales Python alias retained after closure'
        transport['released'] = True
        transport['live_resident_python_aliases_after_close'] = 0
    return close
