"""Check streaming assembly against unchanged attention5, including backward."""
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
import gemma_tiled_efficient_training_v6 as candidate


class StreamedAttentionTests(unittest.TestCase):
    def test_forward_and_inherited_backward_match_across_tail_and_window(self):
        torch.set_num_threads(2)
        self.assertIs(candidate._StreamedBackward.backward, original._GroupedBackward.backward)
        for dtype in (torch.float32, torch.bfloat16):
            for heads, kv_heads, window in ((32, 4, None), (32, 16, 7), (14, 7, 7)):
                with self.subTest(dtype=dtype, kv_heads=kv_heads):
                    module = SimpleNamespace(sliding_window=window, num_key_value_groups=heads//kv_heads, is_causal=True)
                    # Noncontiguous head-first inputs, five tiles and a partial tail.
                    q = torch.randn(1, 35, heads, 8, dtype=dtype).transpose(1, 2).requires_grad_()
                    k = torch.randn(1, 35, kv_heads, 8, dtype=dtype).transpose(1, 2).requires_grad_()
                    v = torch.randn_like(k, requires_grad=True)
                    dy = torch.randn(1, 35, heads, 8, dtype=dtype)
                    scope = original.prior.tiled_attention_forward.__globals__['prior']
                    with patch.object(original.prior, 'sdpa_kernel', side_effect=lambda **kw: nullcontext()), \
                            patch.object(scope, 'QUERY_CHUNK', 8), patch.object(original, 'QUERY_CHUNK', 8), \
                            patch.object(candidate, 'QUERY_CHUNK', 8):
                        expected = original.tiled_attention_forward(module, q, k, v,
                            original.TrainingMask(35, window), scaling=8**-.5, is_causal=True)[0]
                        reference = torch.autograd.grad(expected, (q, k, v), dy)
                        actual = checkpoint(lambda a, b, c: candidate.tiled_attention_forward(module, a, b, c,
                            candidate.TrainingMask(35, window), scaling=8**-.5, is_causal=True)[0],
                            q, k, v, use_reentrant=False)
                        gradients = torch.autograd.grad(actual, (q, k, v), dy)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    for left, right in zip(gradients, reference):
                        torch.testing.assert_close(left, right, rtol=0, atol=0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_same_invalid_mask_and_dtype_are_rejected(self):
        q = torch.randn(1, 32, 5, 8, dtype=torch.bfloat16)
        k = torch.randn(1, 4, 5, 8, dtype=torch.bfloat16)
        module = SimpleNamespace(sliding_window=None, num_key_value_groups=8, is_causal=True)
        for backend in (original, candidate):
            with self.assertRaises(ValueError):
                backend.tiled_attention_forward(module, q, k, k, None, is_causal=True)
            with self.assertRaises(ValueError):
                backend.tiled_attention_forward(module, q, k.float(), k.float(),
                    backend.TrainingMask(5, None), is_causal=True)


if __name__ == '__main__':
    unittest.main()
