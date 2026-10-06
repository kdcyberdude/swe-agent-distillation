"""Independent small CPU descriptor and explicit lifetime checks; no GPU calls."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import torch
import qat_native_marlin_shared_host_mlp_dense_cache_v1 as module


def descriptor(projection='gate_proj', layer=5):
    stem = f'model.language_model.layers.{layer}.mlp.{projection}'
    return {'path': '/CPU/immutable.safetensors', 'stem': stem, 'shape': (4, 3),
        'group_stems': (stem,), 'group_shape': (4, 3), 'output_slice': (0, 4),
        'layer': layer, 'checkpoint_stat': (1, 2, 3, 4)}


class PeerCache(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')
        self.assertFalse(torch.cuda.is_initialized())
        self.cache = module.MLPDenseCache('c' * 64)
        self.weight = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3)

    def tearDown(self):
        self.cache.clear()
        self.assertFalse(torch.cuda.is_initialized())

    def test_every_original_descriptor_storage_offset_and_version_are_bound(self):
        with patch.object(module, 'copy_dense_operand', side_effect=lambda weight, device: weight.clone()) as copied:
            first = self.cache.stage(self.weight, descriptor(), 'cpu')
            changes = [('path', '/different'), ('checkpoint_stat', (1, 2, 3, 5)),
                ('group_stems', ('different',)), ('group_shape', (8, 3)),
                ('output_slice', (4, 8)), ('shape', (3, 4)), ('layer', 6)]
            for key, value in changes:
                with self.subTest(field=key), self.assertRaises((ValueError, RuntimeError)):
                    self.cache.stage(self.weight, {**descriptor(), key: value}, 'cpu')
            # Two contiguous views with equal values but different offsets cannot alias a cached operand.
            storage = torch.cat((self.weight.reshape(-1), self.weight.reshape(-1)))
            second_view = storage[12:].reshape(4, 3)
            with self.assertRaises(ValueError): self.cache.stage(second_view, descriptor(), 'cpu')
            self.weight.add_(1)
            with self.assertRaises(ValueError): self.cache.stage(self.weight, descriptor(), 'cpu')
            self.assertEqual(copied.call_count, 1)
            self.assertIs(first, self.cache._items[descriptor()['stem']][1])

    def test_error_requires_caller_cleanup_and_clear_is_not_allocator_peak(self):
        with patch.object(module, 'copy_dense_operand', side_effect=lambda weight, device: weight.clone()):
            borrowed = self.cache.stage(self.weight, descriptor(), 'cpu')
            self.cache.stage(self.weight, descriptor('up_proj'), 'cpu')
        old = weakref.ref(borrowed)
        with patch.object(module, 'copy_dense_operand', side_effect=RuntimeError('Injected copy failure')):
            with self.assertRaisesRegex(RuntimeError, 'Injected copy failure'):
                self.cache.stage(self.weight, descriptor('down_proj'), 'cpu')
        self.assertEqual(self.cache.readout()['entries'], 2)
        self.assertEqual(self.cache.readout()['retained_bytes'], 48)
        self.cache.clear()
        self.assertTrue(self.cache.empty())
        self.assertIs(old(), borrowed)  # Explicit outside borrow is not falsely counted as cache-owned memory.
        del borrowed
        self.assertIsNone(old())
        with patch.object(module, 'copy_dense_operand', side_effect=RuntimeError('New layer failed')):
            with self.assertRaises(RuntimeError): self.cache.stage(self.weight, descriptor(layer=6), 'cpu')
        self.assertTrue(self.cache.empty())

    def test_real_original_forward_saves_CPU_operand_only_and_no_grad_skips_cache(self):
        cls = module.make_mlp_cached_native_vjp(self.cache)
        saved = []
        ctx = SimpleNamespace(needs_input_grad=(True,), save_for_backward=lambda *values: saved.extend(values))
        inputs = torch.ones((2, 3), dtype=torch.bfloat16)
        selected = descriptor()
        output = object()
        with patch.dict(module.shared._scope, {'shared_native_forward': lambda *args: output}):
            self.assertIs(cls.forward(ctx, inputs, self.weight, selected, 'CPU-provider'), output)
        self.assertEqual(len(saved), 1)
        self.assertIs(saved[0], self.weight)
        self.assertEqual(saved[0].device.type, 'cpu')
        selected['group_stems'] = ('mutated-after-forward',)
        self.assertEqual(ctx._mlp_dense_spec, descriptor())
        self.assertTrue(self.cache.empty())
        with patch.object(module, 'copy_dense_operand', side_effect=AssertionError('No staging for no input gradient')):
            self.assertEqual(cls.backward(SimpleNamespace(needs_input_grad=(False,)), None), (None,) * 4)
        self.assertTrue(self.cache.empty())


if __name__ == '__main__': unittest.main()
