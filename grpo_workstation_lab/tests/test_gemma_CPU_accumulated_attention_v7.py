"""CPU algebra checks for offload and splitting queries sharing one KV head."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import gemma_tiled_efficient_training_v5 as original
import gemma_tiled_efficient_training_v6 as streamed
import gemma_tiled_efficient_training_v7 as candidate


class CPUAccumulationTests(unittest.TestCase):
    def compare(self, dtype, head_chunk):
        torch.set_num_threads(2)
        generator = torch.Generator().manual_seed(17)
        errors = []
        for heads, kv_heads, window in ((32, 4, None), (32, 16, 7), (14, 7, 7), (7, 1, None)):
            module = SimpleNamespace(sliding_window=window, num_key_value_groups=heads // kv_heads, is_causal=True)
            q = torch.randn(1, 35, heads, 8, dtype=dtype, generator=generator).transpose(1, 2).requires_grad_()
            k = torch.randn(1, 35, kv_heads, 8, dtype=dtype, generator=generator).transpose(1, 2).requires_grad_()
            v = torch.randn(k.shape, dtype=dtype, generator=generator, requires_grad=True)
            dy = torch.randn(1, 35, heads, 8, dtype=dtype, generator=generator)
            scope = original.prior.tiled_attention_forward.__globals__['prior']
            with patch.object(original.prior, 'sdpa_kernel', side_effect=lambda **kw: nullcontext()), \
                    patch.object(scope, 'QUERY_CHUNK', 8), patch.object(original, 'QUERY_CHUNK', 8), \
                    patch.object(streamed, 'QUERY_CHUNK', 8), patch.object(candidate, 'QUERY_CHUNK', 8), \
                    patch.object(candidate, 'BACKWARD_QUERY_HEAD_CHUNK', head_chunk):
                reference = original.tiled_attention_forward(module, q, k, v,
                    original.TrainingMask(35, window), scaling=8**-.5, is_causal=True)[0]
                reference_grads = torch.autograd.grad(reference, (q, k, v), dy)
                actual = checkpoint(lambda a, b, c: candidate.tiled_attention_forward(module, a, b, c,
                    candidate.TrainingMask(35, window), scaling=8**-.5, is_causal=True)[0],
                    q, k, v, use_reentrant=False)
                actual_grads = torch.autograd.grad(actual, (q, k, v), dy)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            for left, right in zip(actual_grads, reference_grads):
                self.assertEqual(left.dtype, right.dtype)
                self.assertEqual(left.device, right.device)
                self.assertTrue(torch.isfinite(left).all())
                if head_chunk == 8:
                    torch.testing.assert_close(left, right, rtol=0, atol=0)
                elif dtype == torch.float32:
                    torch.testing.assert_close(left, right, rtol=3e-5, atol=3e-6)
                errors.append(float((left.float() - right.float()).abs().max()))
        self.assertFalse(torch.cuda.is_initialized())
        return errors

    def test_offload_alone_preserves_existing_accumulation_exactly(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self.compare(dtype, 8)

    def test_four_head_split_FP32_algebra_and_BF16_rounding_observation(self):
        self.compare(torch.float32, 4)
        errors = self.compare(torch.bfloat16, 4)
        # Observe cast/reduction differences; fixed CUDA/actor gates stay separate.
        print({'BF16_gradient_max_absolute_errors': errors, 'CUDA_initialized': False,
            'numerical_qualification': False})


if __name__ == '__main__':
    unittest.main()
