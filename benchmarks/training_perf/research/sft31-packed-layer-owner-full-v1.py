"""Conditional full60 original-axis packed transport; original owner math intact."""
import importlib.util
from pathlib import Path
from types import MethodType
import weakref

HERE = Path(__file__).resolve().parent
RESIDENT_BYTES = 2745862560


def helpers():
    spec = importlib.util.spec_from_file_location('sealed_packed_owner_layout_v1', HERE / 'sft31-packed-layer-owner-v1.draft.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def install(owner, checkpoint, layouts, expected_hashes, decode_weight):
    """Explicit candidate, after original strictassign; warmup-only validation."""
    import torch
    import torch.distributed as dist
    from safetensors import safe_open
    layout = helpers()
    assert owner.phase == 'idle' and owner.current is None and not owner.full
    assert set(owner.entries) == set(range(60)) and sum(map(len, owner.entries.values())) == 410
    assert {s for rows in owner.entries.values() for s, _, _ in rows} == set(layouts) == set(expected_hashes)
    assert dist.get_world_size() == 6 and owner.device == torch.device('cuda', torch.cuda.current_device())
    rank = dist.get_rank()
    resident, descriptors, versions = {}, {}, {}
    with safe_open(checkpoint, framework='pt', device='cpu') as reader:
        for layer, entries in owner.entries.items():
            rows, local_bytes = layout.packed_descriptors(entries)
            for row in rows:
                assert [row['n'], row['k']] == layouts[row['stem']]['shape']
                assert reader.get_slice(row['stem'] + '.weight_packed').get_shape() == [row['n'], row['k'] // 8]
                assert reader.get_slice(row['stem'] + '.weight_scale').get_shape() == [row['n'], row['k'] // 32]
            local = layout.pack_local_cpu(reader, rows, rank).to(owner.device)
            resident[layer], versions[layer] = local, local._version
            descriptors[layer] = (rows, local_bytes)
    assert sum(t.numel() for t in resident.values()) == RESIDENT_BYTES
    ledger = {'resident_local_packed_bytes': RESIDENT_BYTES,
        'original_ignored_dense_local_bytes': sum(m.weight.to_local().numel() * 2 for rows in owner.entries.values() for _, m, _ in rows),
        'CPU_setup_represented_reference_hashes': len(expected_hashes), 'warmup_D2H_full_weight_hashes': 0,
        'measured_D2H_full_weight_hashes': 0, 'warmup_layers_validated': [], 'updates': [],
        'released': False, 'validation_mode': None}
    active = {'validate': None, 'gathers': [], 'ordinal': 0}

    def acquire(self, layer):
        layout.validate_entry(self, layer)
        assert active['validate'] in (True, False)
        refs = [weakref.ref(value) for value in self.full.values()]
        self.release()
        assert all(ref() is None for ref in refs), 'Prior dense layer Python alias survives transition'
        rows, local_bytes = descriptors[layer]
        local = resident[layer]
        assert local._version == versions[layer] and local.device == self.device
        assert local.dtype == torch.uint8 and local.is_contiguous() and local.numel() == local_bytes
        gathered = local.new_empty(6 * local_bytes)
        dist.all_gather_into_tensor(gathered, local)
        full = {}
        for row in rows:
            q, scales = layout.unpack_projection_packed(gathered, row, local_bytes)
            value = decode_weight(q, scales)
            assert value.dtype == torch.bfloat16 and value.device == self.device
            assert list(value.shape) == layouts[row['stem']]['shape'] and value.is_contiguous()
            if active['validate']:
                assert layout.digest(value) == expected_hashes[row['stem']], 'Original represented BF16 bytes changed'
                ledger['warmup_D2H_full_weight_hashes'] += 1
            full[row['stem']] = value
            del q, scales, value
        del gathered
        self.full, self.current = full, layer
        self.cursor += 1
        observation = {'layer': layer, 'weight_data_collectives': 1,
            'logical_gather_output_bytes': 6 * local_bytes,
            'retained_dense_bytes': sum(t.numel() * t.element_size() for t in full.values()),
            'D2H_full_weight_hashes': len(rows) if active['validate'] else 0}
        self.observations.append(observation)
        active['gathers'].append(observation)
        if active['validate']:
            ledger['warmup_layers_validated'].append(layer)

    owner.acquire = MethodType(acquire, owner)

    def begin():
        validate = active['ordinal'] == 0
        assert active['ordinal'] in (0, 1)
        if not validate:
            assert ledger['warmup_D2H_full_weight_hashes'] == 410
            assert ledger['warmup_layers_validated'] == list(reversed(range(60)))
        active.update(validate=validate, gathers=[])
        ledger['validation_mode'] = 'warmup_hashes' if validate else 'measured_no_fullweight_exports'
        owner.begin_backward_step()

    def end():
        refs = [weakref.ref(value) for value in owner.full.values()]
        owner.end_backward_step()
        assert all(ref() is None for ref in refs) and not owner.full and owner.current is None and owner.phase == 'idle'
        assert [row['layer'] for row in active['gathers']] == list(reversed(range(60)))
        assert len(active['gathers']) == 60
        if not active['validate']:
            assert all(row['D2H_full_weight_hashes'] == 0 for row in active['gathers'])
        ledger['updates'].append({'ordinal': active['ordinal'], 'warmup': active['validate'],
            'gathers': active['gathers'], 'owner_idle_dense_aliases_gone': True})
        active['ordinal'] += 1

    def close():
        assert active['ordinal'] == 2 and owner.phase == 'idle' and not owner.full and owner.current is None
        assert ledger['warmup_D2H_full_weight_hashes'] == 410 and ledger['measured_D2H_full_weight_hashes'] == 0
        refs = [weakref.ref(value) for value in resident.values()]
        resident.clear()
        assert all(ref() is None for ref in refs)
        ledger.update(released=True, live_resident_python_aliases_after_close=0)
    return begin, end, close, ledger
