"""Tiny CPU storage controls and the unchanged full BF16 input-VJP calculation."""
from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import qat_native_marlin_shared_host_mlp_dense_cache_v1 as candidate


def spec(layer=0, projection='gate_proj', shape=(4, 3)):
    stem = f'model.language_model.layers.{layer}.mlp.{projection}'
    return {'stem': stem, 'layer': layer, 'shape': shape, 'path': '/fixture/immutable.safetensors',
        'checkpoint_stat': (1, 2, 3, 4), 'group_stems': (stem,), 'group_shape': shape,
        'output_slice': (0, shape[0])}


@contextmanager
def reduction_control(value):
    old = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = value
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = old


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.cache = candidate.MLPDenseCache('a' * 64)
        self.weight = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3)

    def test_three_operand_reuse_and_exact_owned_bytes(self):
        with patch.object(candidate, 'copy_dense_operand', side_effect=lambda weight, device: weight.clone()) as copied:
            for projection in ('gate_proj', 'up_proj', 'down_proj'):
                first = self.cache.stage(self.weight, spec(projection=projection), 'cpu')
                self.assertIs(first, self.cache.stage(self.weight, spec(projection=projection), 'cpu'))
            self.assertEqual(copied.call_count, 3)
        self.assertEqual(self.cache.readout()['retained_bytes'], 72)
        self.assertEqual(self.cache.readout()['hits'], 3)
        self.cache.clear()
        self.assertTrue(self.cache.empty())
        self.assertEqual(self.cache.readout()['retained_bytes'], 0)

    def test_old_layer_released_before_next_copy(self):
        with patch.object(candidate, 'copy_dense_operand', side_effect=lambda weight, device: weight.clone()):
            first = self.cache.stage(self.weight, spec(), 'cpu')
        old = weakref.ref(first)
        del first
        def copy_next(weight, device):
            self.assertIsNone(old())
            self.assertTrue(self.cache.empty())
            return weight.clone()
        with patch.object(candidate, 'copy_dense_operand', side_effect=copy_next):
            self.cache.stage(self.weight, spec(layer=1), 'cpu')
        self.assertEqual(self.cache.readout()['layer_changes'], 1)
        self.assertEqual(self.cache.readout()['retained_bytes'], 24)

    def test_dtype_size_backing_and_device_identity_refusal(self):
        with patch.object(candidate, 'copy_dense_operand', side_effect=lambda weight, device: weight.clone()) as copied:
            self.cache.stage(self.weight, spec(), 'cpu')
            for weight, selected in [(self.weight.float(), spec()),
                    (self.weight.reshape(3, 4), spec(shape=(3, 4))), (self.weight.clone(), spec()),
                    (self.weight, {**spec(), 'checkpoint_stat': (1, 2, 3, 5)})]:
                with self.subTest(shape=tuple(weight.shape)), self.assertRaises((ValueError, RuntimeError)):
                    self.cache.stage(weight, selected, 'cpu')
            with self.assertRaises(ValueError): self.cache.stage(self.weight, spec(), torch.device('cuda', 0))
            self.weight.add_(1)
            with self.assertRaises(ValueError): self.cache.stage(self.weight, spec(), 'cpu')
            self.assertEqual(copied.call_count, 1)

    def test_hard_cap_and_free_bytes_refuse_before_copy(self):
        for args in [('b' * 64, candidate.MLP_DENSE_LIMIT_BYTES + 1), ('mutable', 24)]:
            with self.assertRaises(ValueError): candidate.MLPDenseCache(*args)
        tight = candidate.MLPDenseCache('b' * 64, cap_bytes=23)
        with patch.object(candidate, 'copy_dense_operand') as copied:
            with self.assertRaises(ValueError): tight.stage(self.weight, spec(), 'cpu')
            copied.assert_not_called()
        combined = candidate.MLPDenseCache('b' * 64, cap_bytes=48)
        with patch.object(candidate, 'copy_dense_operand', side_effect=lambda weight, device: weight.clone()) as copied:
            combined.stage(self.weight, spec(projection='gate_proj'), 'cpu')
            combined.stage(self.weight, spec(projection='up_proj'), 'cpu')
            with self.assertRaises(ValueError): combined.stage(self.weight, spec(projection='down_proj'), 'cpu')
            self.assertEqual(copied.call_count, 2)
            self.assertEqual(combined.retained_bytes, 48)
        with patch.object(candidate, 'free_device_bytes', return_value=23), patch.object(candidate, 'copy_dense_operand') as copied:
            with self.assertRaises(ValueError): self.cache.stage(self.weight, spec(), 'cpu')
            copied.assert_not_called()
        self.assertTrue(self.cache.empty())

    def test_no_attention_operand_cache(self):
        selected = {**spec(), 'stem': 'model.language_model.layers.0.self_attn.q_proj'}
        with self.assertRaises(ValueError): self.cache.stage(self.weight, selected, 'cpu')
        cls = candidate.make_mlp_cached_native_vjp(self.cache)
        ctx = SimpleNamespace(saved_tensors=(self.weight,), needs_input_grad=(True,), _mlp_dense_spec=selected)
        grad = torch.ones((2, 4), dtype=torch.bfloat16)
        with reduction_control(False):
            expected = candidate.shared.SharedHostDenseNativeMarlinVJP.backward(ctx, grad)
            actual = cls.backward(ctx, grad)
        self.assertTrue(torch.equal(actual[0].view(torch.uint8), expected[0].view(torch.uint8)))
        self.assertTrue(self.cache.empty())

    def test_original_full_bf16_matmul_byte_parity_and_reduction_guard(self):
        cls = candidate.make_mlp_cached_native_vjp(self.cache)
        ctx = SimpleNamespace(saved_tensors=(self.weight,), needs_input_grad=(True,), _mlp_dense_spec=spec())
        grad = torch.tensor([[.25, -.5, 1., 2.], [1., 3., -2., .125]], dtype=torch.bfloat16)
        with reduction_control(False), \
                patch.object(candidate, 'copy_dense_operand', side_effect=lambda weight, device: weight.clone()) as copied:
            expected = candidate.shared.SharedHostDenseNativeMarlinVJP.backward(ctx, grad)
            for _ in range(2):
                actual = cls.backward(ctx, grad)
                self.assertTrue(torch.equal(actual[0].view(torch.uint8), expected[0].view(torch.uint8)))
                self.assertEqual(actual[1:], expected[1:])
            self.assertEqual(copied.call_count, 1)
        self.cache.clear()
        with reduction_control(True):
            with self.assertRaises(RuntimeError): cls.backward(ctx, grad)
        self.assertTrue(self.cache.empty())

    def test_forward_retains_exact_spec_without_gpu_context(self):
        cls = candidate.make_mlp_cached_native_vjp(self.cache)
        selected, ctx, result = spec(), SimpleNamespace(), object()
        with patch.object(candidate.shared.SharedHostDenseNativeMarlinVJP, 'forward', return_value=result) as forward:
            self.assertIs(cls.forward(ctx, 'inputs', self.weight, selected, 'provider'), result)
            forward.assert_called_once_with(ctx, 'inputs', self.weight, selected, 'provider')
        self.assertEqual(ctx._mlp_dense_spec, selected)
        self.assertIsNot(ctx._mlp_dense_spec, selected)
        self.assertEqual(set(vars(ctx)), {'_mlp_dense_spec'})
        self.assertTrue(self.cache.empty())


if __name__ == '__main__':
    unittest.main()
