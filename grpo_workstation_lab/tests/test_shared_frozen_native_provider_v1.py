"""Header/meta and tiny byte fixtures; builders never execute on real weights/GPU."""
import copy
import json
import gc
import mmap
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G / 'adapters'))
import shared_frozen_native_provider_v1 as provider


def actual_header_meta_specs():
    header = provider.native.checkpoint_header(provider.native.BASE / 'model.safetensors')
    policy = torch.nn.Module(); policy.text_model = torch.nn.Module()
    policy.text_model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(60)])
    for key, entry in header.items():
        if not key.startswith('model.language_model.layers.') or not key.endswith('.weight_packed'):
            continue
        stem = key.removesuffix('.weight_packed')
        components = stem.split('.')[4:]; layer = policy.text_model.layers[int(stem.split('.')[3])]
        for name in components[:-1]:
            if not hasattr(layer, name): setattr(layer, name, torch.nn.Module())
            layer = getattr(layer, name)
        n, packed_k = entry['shape']
        linear = torch.nn.Linear(packed_k * 8, n, bias=False, dtype=torch.bfloat16, device='meta')
        linear.weight.requires_grad_(False); setattr(layer, components[-1], linear)
    provider.native.select_native_marlin_base(policy, provider.native.BASE)
    specs = {name + '.weight': module._actor_native_marlin_spec for name, module in policy.named_modules()
        if hasattr(module, '_actor_native_marlin_spec')}
    return specs, header


class SharedProvider(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs, cls.header = actual_header_meta_specs()
        cls.plan = provider.layout_from_original_specs(cls.specs, cls.header)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.distributed.is_initialized())

    def test_actual_header_meta_exact_sizes_and_global_k_alias(self):
        plan = self.plan
        self.assertEqual(plan['lengths'], {'dense': 58573455360, 'packed': 16535715840})
        self.assertEqual(len(plan['specs']), 410); self.assertEqual(len(plan['groups']), 240)
        self.assertEqual(len(plan['layout']), 410 + 2 * 240)
        self.assertEqual(sum(len(set(spec['group_stems'])) < len(spec['group_stems'])
            for spec in plan['groups'].values()), 10)
        for region in ('dense', 'packed'):
            entries = sorted((offset, size) for r, offset, size in plan['layout'].values() if r == region)
            self.assertEqual(entries[0][0], 0)
            self.assertTrue(all(offset + size == next_offset for (offset, size), (next_offset, _) in zip(entries, entries[1:])))
            self.assertEqual(sum(size for _, size in entries), plan['lengths'][region])
        self.assertFalse(plan['actual_source_bytes_verified'])

    def test_header_source_and_group_drift_refused(self):
        name = next(iter(self.specs)); stem = self.specs[name]['stem']
        for part, field, value in [('weight_packed', 'dtype', 'I64'), ('weight_scale', 'dtype', 'F32'),
                ('weight_scale', 'shape', [1, 1])]:
            header = copy.deepcopy(self.header); header[stem + '.' + part][field] = value
            with self.assertRaises(ValueError): provider.layout_from_original_specs(self.specs, header)
        specs = copy.deepcopy(self.specs); specs[name]['stem'] = next(s['stem'] for k, s in specs.items() if k != name)
        with self.assertRaises(ValueError): provider.layout_from_original_specs(specs, self.header)

    def test_JSON_roundtrip_restores_only_exact_native_tuple_fields(self):
        plan = provider._checked_plan(json.loads(json.dumps(self.plan)))
        self.assertEqual(plan, self.plan)
        for spec in plan['groups'].values():
            self.assertIsInstance(spec['group_stems'], tuple)
            hash((spec['path'], spec['group_stems'], spec['group_shape']))
        bad = json.loads(json.dumps(self.plan)); bad['lengths']['packed'] += 1
        with self.assertRaises(ValueError): provider._checked_plan(bad)
        specs = copy.deepcopy(self.specs); del specs[next(iter(specs))]
        with self.assertRaises(ValueError): provider.layout_from_original_specs(specs, self.header)

    def test_small_creator_copy_raw_bytes_dtype_and_release(self):
        raw = bytearray(12)
        backing = type('TinyUnqualifiedBacking', (), {'creator_view': lambda self, name: memoryview(raw)})()
        plan = {'descriptors': {'fixture': {'dtype': 'bfloat16', 'shape': [2, 3], 'stride': [3, 1]}}}
        value = torch.arange(6).reshape(2, 3).to(torch.bfloat16)
        self.assertEqual(provider._copy_creator(backing, plan, 'fixture', value), provider._hash_tensor(value))
        self.assertEqual(bytes(raw), value.view(torch.uint8).numpy().tobytes())
        raw.extend(b'x')  # Creator helper released its tensor and buffer exports.
        with self.assertRaises(ValueError): provider._copy_creator(backing, plan, 'fixture', value.float())

    def test_readonly_view_holds_mapping_until_all_tensors_gone(self):
        with tempfile.TemporaryFile() as handle:
            handle.write(bytes(12)); handle.flush()
            actual = provider.ReadonlySharedProvider.__new__(provider.ReadonlySharedProvider)
            actual.plan = {'layout': {'fixture': ('dense', 0, 12)},
                'descriptors': {'fixture': {'dtype': 'bfloat16', 'shape': [2, 3], 'stride': [3, 1]}}}
            actual._maps = {'dense': mmap.mmap(handle.fileno(), 12, access=mmap.ACCESS_READ)}
            actual._views, actual._fds = [], []
            value = actual._view('fixture')
            self.assertEqual(tuple(value.shape), (2, 3))
            with self.assertRaises(ValueError): actual.close()
            del value; gc.collect(); actual.close()

    def test_GPU_builder_owner_refusal_precedes_any_native_or_CUDA(self):
        with patch.object(provider, 'require_owner', side_effect=ValueError('CPU_INVALID_OWNER')), \
                patch.object(provider.native, '_native_prepared', side_effect=AssertionError('GPU builder reached')):
            with self.assertRaisesRegex(ValueError, 'CPU_INVALID_OWNER'):
                provider.build_prepared_creator(None, self.plan, torch.device('cuda', 0), {}, {}, {}, {})
        with self.assertRaises((KeyError, ValueError, FileNotFoundError)):
            provider.ReadonlySharedProvider(self.plan, {}, {'main_pid': -1})

    def test_borrowed_creator_released_view_still_keeps_tensor_owner(self):
        with tempfile.TemporaryFile() as handle:
            handle.write(bytes(16)); handle.flush()
            writer = provider.BorrowedPackedCreator.__new__(provider.BorrowedPackedCreator)
            writer.plan = {'layout': {'q': ('packed', 0, 16), 'dense': ('dense', 0, 16)}}
            writer._fd = os.dup(handle.fileno())
            writer._map = mmap.mmap(writer._fd, 16, access=mmap.ACCESS_WRITE); writer._views = []
            with self.assertRaises(ValueError): writer.creator_view('dense')
            view = writer.creator_view('q'); tensor = torch.frombuffer(view, dtype=torch.int32)
            view.release(); del view
            with self.assertRaises(ValueError): writer.close()
            del tensor; gc.collect(); writer.close()

    def test_exact_fd_fstat_and_each_required_seal_boundary(self):
        with tempfile.TemporaryFile() as handle:
            handle.write(bytes(16)); handle.flush(); stat = os.fstat(handle.fileno())
            owner = {'main_pid': os.getpid()}
            entry = {'path': f'/proc/{os.getpid()}/fd/{handle.fileno()}',
                'fstat': [stat.st_dev, stat.st_ino, stat.st_size]}
            for seal in (0, 14, 13, 11, 7):
                with patch.object(provider.fcntl, 'fcntl', return_value=seal):
                    with self.assertRaises(ValueError): provider._open_owner_fd(entry, owner, 16, True)
            with patch.object(provider.fcntl, 'fcntl', return_value=15):
                fd = provider._open_owner_fd(entry, owner, 16, True); os.close(fd)
                with self.assertRaises(ValueError): provider._open_owner_fd(entry, owner, 16, False)
            wrong = dict(entry, fstat=[stat.st_dev, stat.st_ino + 1, stat.st_size])
            with patch.object(provider.fcntl, 'fcntl', return_value=15):
                with self.assertRaises(ValueError): provider._open_owner_fd(wrong, owner, 16, True)


if __name__ == '__main__': unittest.main()
