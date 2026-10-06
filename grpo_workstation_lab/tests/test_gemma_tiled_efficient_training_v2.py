"""CPU math substitution checks FP32-work tile offsets, gradients and BF16 layout."""

from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import gemma_tiled_efficient_training_v2 as candidate


class FP32Work(unittest.TestCase):
    def test_original_positions_outputs_and_all_gradients_with_cpu_math_substitution(self):
        torch.set_num_threads(2)
        for dtype in (torch.float32, torch.bfloat16):
            for window in (None, 1024):
                with self.subTest(dtype=dtype, window=window):
                    g = torch.Generator().manual_seed(20261001)
                    q = torch.randn(1, 4, 1027, 16, generator=g).to(dtype).requires_grad_()
                    k = torch.randn(1, 2, 1027, 16, generator=g).to(dtype).requires_grad_()
                    v = torch.randn(1, 2, 1027, 16, generator=g).to(dtype).requires_grad_()
                    upstream = torch.randn(1, 1027, 4, 16, generator=g)
                    positions = torch.arange(1027)
                    mask = positions[:, None] >= positions[None, :]
                    if window is not None:
                        mask &= positions[None, :] > positions[:, None] - window
                    # Same explicit FP32 work and final BF16 cast in a full
                    # CPU reference. Actual GPU/native-BF16 acceptance remains
                    # the original probe's unchanged separate numerical gate.
                    reference = torch.nn.functional.scaled_dot_product_attention(q.float(),
                        k.float().repeat_interleave(2, 1), v.float().repeat_interleave(2, 1),
                        attn_mask=mask[None, None], scale=1.).to(dtype).transpose(1, 2)
                    expected = torch.autograd.grad((reference.float() * upstream).sum(), (q, k, v))
                    module = SimpleNamespace(is_causal=True, sliding_window=window, num_key_value_groups=2)
                    with patch.object(candidate, "sdpa_kernel", side_effect=lambda **kw: nullcontext()):
                        actual, weights = candidate.tiled_attention_forward(module, q, k, v,
                            candidate.TrainingMask(1027, window), scaling=1.)
                        gradients = torch.autograd.grad((actual.float() * upstream).sum(), (q, k, v))
                    self.assertIsNone(weights)
                    self.assertEqual(actual.dtype, dtype)
                    torch.testing.assert_close(actual, reference, atol=2e-5 if dtype==torch.float32 else .015625, rtol=0)
                    for result, target in zip(gradients, expected):
                        self.assertEqual(result.dtype, dtype)
                        torch.testing.assert_close(result, target, atol=1e-4 if dtype==torch.float32 else .125, rtol=0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_geometry_guards_and_original_dtype_are_preserved(self):
        q = torch.zeros(1, 4, 2, 8, dtype=torch.bfloat16)
        k = torch.zeros(1, 2, 2, 8, dtype=torch.bfloat16)
        module = SimpleNamespace(is_causal=True, sliding_window=None, num_key_value_groups=2)
        with self.assertRaisesRegex(ValueError, "matching FP32 or BF16"):
            candidate.tiled_attention_forward(module, q, k.float(), k, candidate.TrainingMask(2,None))
        with self.assertRaisesRegex(ValueError, "Training mask"):
            candidate.tiled_attention_forward(module, q, k, k, candidate.TrainingMask(3,None))
        with self.assertRaisesRegex(ValueError, "zero-dropout"):
            candidate.tiled_attention_forward(module, q, k, k, candidate.TrainingMask(2,None), dropout=.1)


if __name__ == "__main__":
    unittest.main()
