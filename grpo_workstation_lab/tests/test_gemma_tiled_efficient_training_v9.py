"""CPU math substitution; actual BF16 efficient GPU dispatch remains separate."""
from pathlib import Path
import inspect
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import gemma_tiled_efficient_training_v9 as candidate
import qat_bf16_recomputed_policy_v25 as original_factory
import qat_bf16_recomputed_policy_v26 as factory


class FocusedChecks(unittest.TestCase):
    def test_tail_forward_all_input_gradients_and_CPU_saved_tensors(self):
        torch.set_num_threads(1)
        for window in (None, 17):
            generator = torch.Generator().manual_seed(2026100302)
            q = torch.randn(1, 4, 1025, 8, generator=generator).mul(.2).to(torch.bfloat16).requires_grad_()
            k = torch.randn(1, 2, 1025, 8, generator=generator).mul(.2).to(torch.bfloat16).requires_grad_()
            v = torch.randn(1, 2, 1025, 8, generator=generator).mul(.2).to(torch.bfloat16).requires_grad_()
            positions = torch.arange(1025)
            allowed = positions[None, :] <= positions[:, None]
            if window is not None: allowed &= positions[None, :] > positions[:, None] - window
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                reference = torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(2, 1),
                    v.repeat_interleave(2, 1), attn_mask=allowed[None, None], scale=1.).transpose(1, 2)
            expected = torch.autograd.grad(reference.float().square().mean(), (q, k, v))
            module = SimpleNamespace(is_causal=True, sliding_window=window, num_key_value_groups=2)
            with patch.object(candidate, 'sdpa_kernel', side_effect=lambda **kwargs: sdpa_kernel(backends=[SDPBackend.MATH])), \
                    torch.autograd.graph.save_on_cpu(pin_memory=False):
                actual, weights = candidate.tiled_attention_forward(module, q, k, v,
                    candidate.TrainingMask(1025, window), scaling=1.)
                gradients = torch.autograd.grad(actual.float().square().mean(), (q, k, v))
            self.assertIsNone(weights)
            torch.testing.assert_close(actual, reference, atol=.00390625, rtol=0)
            for gradient, target in zip(gradients, expected):
                self.assertEqual(gradient.dtype, torch.bfloat16)
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.float().norm().item(), 0)
                torch.testing.assert_close(gradient, target, atol=1e-7, rtol=.05)
        self.assertFalse(torch.cuda.is_initialized())

    def test_forward_and_backward_bytecode_rebind_only_primitive(self):
        self.assertIs(candidate._BF16ReleasedInputsBackward.forward.__code__, candidate._forward.__code__)
        self.assertIs(inspect.unwrap(candidate._BF16ReleasedInputsBackward.backward).__code__, candidate._backward.__code__)
        self.assertIs(candidate.training_mask, candidate.previous.training_mask)
        q = torch.zeros(1, 4, 2, 8, dtype=torch.bfloat16)
        k = torch.zeros(1, 2, 2, 8, dtype=torch.bfloat16)
        module = SimpleNamespace(is_causal=True, sliding_window=None, num_key_value_groups=2)
        with self.assertRaisesRegex(ValueError, 'Training mask'):
            candidate.tiled_attention_forward(module, q, k, k, candidate.TrainingMask(3, None))
        with self.assertRaisesRegex(ValueError, 'zero-dropout'):
            candidate.tiled_attention_forward(module, q, k, k, candidate.TrainingMask(2, None), dropout=.1)
        with self.assertRaisesRegex(ValueError, 'BF16 query'):
            candidate._attend(q.float(), k, k, 0, 0, None, 1.)

    def test_factory_preserves_existing_meta_parameters_and_native_hooks(self):
        policy = original_factory.make_policy(Path(__file__).resolve().parents[2] / 'models/gemma-4-31b-it-qat-w4a16-ct')
        parameters = {name: id(value) for name, value in policy.named_parameters()}
        modules = {name: id(value) for name, value in policy.named_modules()}
        keys = tuple(policy.state_dict())
        with patch.object(factory.previous, 'make_policy', return_value=policy):
            selected = factory.make_policy(None)
        self.assertIs(selected, policy)
        self.assertEqual(parameters, {name: id(value) for name, value in selected.named_parameters()})
        self.assertEqual(modules, {name: id(value) for name, value in selected.named_modules()})
        self.assertEqual(keys, tuple(selected.state_dict()))
        self.assertTrue(all(value.is_meta for value in selected.parameters()))
        self.assertEqual(selected.config._attn_implementation, candidate.NAME)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
