from contextlib import nullcontext
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R/'grpo_workstation_lab/adapters'))
import gemma_tiled_efficient_training_v2 as old
import gemma_tiled_efficient_training_v3 as new


class GroupedAttentionTests(unittest.TestCase):
    def test_forward_and_gradients_preserve_masks_offsets_and_partial_head_groups(self):
        generator = torch.Generator().manual_seed(17)
        for window in (None, 7):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(window=window, dtype=dtype):
                    q = torch.randn(1, 14, 13, 8, generator=generator, dtype=dtype).requires_grad_()
                    k = torch.randn(1, 7, 39, 8, generator=generator).requires_grad_()
                    v = torch.randn(1, 7, 39, 8, generator=generator).requires_grad_()
                    dy = torch.randn(q.shape, generator=generator, dtype=dtype)
                    with patch.object(old, 'sdpa_kernel', side_effect=lambda **kw: nullcontext()), patch.object(new, 'sdpa_kernel', side_effect=lambda **kw: nullcontext()):
                        expected = old._attend(q, k, v, 26, 0, window, 8**-0.5)
                        expected_grad = torch.autograd.grad(expected, (q,k,v), dy)
                        actual = new._attend(q, k, v, 26, 0, window, 8**-0.5)
                        actual_grad = torch.autograd.grad(actual, (q,k,v), dy)
                    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)
                    for left, right in zip(actual_grad, expected_grad):
                        torch.testing.assert_close(left, right, rtol=3e-5, atol=3e-6)

    def test_repeated_kv_is_limited_to_four_original_heads(self):
        seen = []
        original = new.repeat_kv
        def observe(tensor, groups):
            seen.append(tensor.shape[1])
            return original(tensor, groups)
        with patch.object(new, 'repeat_kv', side_effect=observe), patch.object(new, 'sdpa_kernel', side_effect=lambda **kw: nullcontext()):
            new._attend(torch.zeros(1,32,3,8), torch.zeros(1,16,9,8), torch.zeros(1,16,9,8), 6,0,None,8**-0.5)
        self.assertEqual(seen, [4]*8)


if __name__ == '__main__':
    unittest.main()
