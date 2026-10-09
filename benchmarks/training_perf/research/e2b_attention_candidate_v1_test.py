"""Small CPU checks of GQA derivatives, masks and prespecified error handling."""
import unittest
import torch
from e2b_attention_candidate_v1_math import reference, fp32_attention, assess


class Tests(unittest.TestCase):
    def test_analytic_FP64_GQA_matches_autograd_shared_KV(self):
        generator = torch.Generator().manual_seed(17)
        q, k, v = [torch.randn(s, generator=generator, dtype=torch.float64).mul(.1).requires_grad_()
            for s in ((8, 1, 256), (1, 122, 256), (1, 122, 256))]
        g = torch.randn(q.shape, generator=generator, dtype=torch.float64).mul(.0625)
        refs, magnitudes, bounds = reference(q.detach(), k.detach(), v.detach(), g)
        y = (q @ k.transpose(-1, -2)).softmax(-1) @ v
        grads = torch.autograd.grad(y, (q, k, v), g)
        for name, expected in zip(('Y', 'gQ', 'gK', 'gV'), (y, *grads)):
            torch.testing.assert_close(refs[name], expected, rtol=1e-12, atol=1e-15)
            self.assertTrue(torch.isfinite(bounds[name]).all() and (bounds[name] >= 0).all())

    def test_last_query_all122_keys_and_BF16_forward_backward(self):
        q = torch.zeros(8, 1, 256, dtype=torch.bfloat16, requires_grad=True)
        k = torch.zeros(1, 122, 256, dtype=torch.bfloat16, requires_grad=True)
        v = torch.ones(1, 122, 256, dtype=torch.bfloat16, requires_grad=True)
        v.data[:, 0] = 0
        y = fp32_attention(q, k, v)
        self.assertEqual(y.dtype, torch.bfloat16)
        torch.testing.assert_close(y, torch.full_like(y, 121 / 122), rtol=0, atol=0)
        grads = torch.autograd.grad(y, (q, k, v), torch.full_like(y, .0625))
        self.assertTrue(all(t.dtype == torch.bfloat16 and torch.isfinite(t).all() for t in grads))
        self.assertTrue(torch.equal(grads[0], torch.zeros_like(q)))
        # A top-left is_causal=True mask with querylength1 would incorrectly select key0.
        wrong = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1., enable_gqa=True)
        self.assertTrue(torch.equal(wrong, torch.zeros_like(wrong)))

    def test_error_policy_rejects_large_row_and_accepts_declared_cancellation_bound(self):
        ref = torch.full((1, 2, 256), .001, dtype=torch.float64)
        actual = ref.to(torch.bfloat16); actual[0, 0, 0] = .001025
        magnitude = torch.ones_like(ref); bound = torch.full_like(ref, .00002)
        result = assess(actual, ref, magnitude, bound)
        self.assertFalse(result['strict_original_pass'])
        self.assertTrue(result['cancellation_aware_pass'])
        actual[0, 1, :] = .1
        bad = assess(actual, ref, magnitude, bound)
        self.assertFalse(bad['cancellation_aware_pass']); self.assertIn([0, 1], bad['row_failures'])
        self.assertEqual(len(bad['all_aware_outliers']), 256)


if __name__ == '__main__': unittest.main()
