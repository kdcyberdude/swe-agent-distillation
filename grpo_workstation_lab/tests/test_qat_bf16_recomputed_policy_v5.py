"""The diagnosed norm fix preserves frozen parameters and actual per-token math."""

from pathlib import Path
import sys
import unittest

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import qat_bf16_recomputed_policy_v5 as candidate
from qat_train import BASE


class NormControls(unittest.TestCase):
    def test_outputs_and_input_gradients_across_chunk_boundary(self):
        torch.set_num_threads(2)
        for dtype in (torch.float32, torch.bfloat16):
            for scaled in (False, True):
                for shape in ((1, 1031, 5376), (1, 1031, 4, 512)):
                    with self.subTest(dtype=dtype, scaled=scaled, shape=shape):
                        original = Gemma4RMSNorm(shape[-1], with_scale=scaled).to(dtype)
                        original.requires_grad_(False)
                        replacement = candidate.RecomputedRMSNorm(original)
                        if scaled:
                            self.assertIs(replacement.weight, original.weight)
                        self.assertEqual(list(original.state_dict()), list(replacement.state_dict()))
                        left = torch.randn(shape, dtype=dtype, requires_grad=True)
                        right = left.detach().clone().requires_grad_(True)
                        upstream = torch.randn(shape, dtype=dtype)
                        expected = original(left)
                        actual = checkpoint(replacement, right, use_reentrant=False)
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                        expected.backward(upstream)
                        actual.backward(upstream)
                        torch.testing.assert_close(right.grad, left.grad, atol=0, rtol=0)
                        self.assertFalse(any(p.requires_grad for p in replacement.parameters()))
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_meta_topology_and_checkpoint_keys(self):
        old = candidate.prior.make_policy(BASE)
        policy = candidate.make_policy(BASE)
        self.assertEqual(list(old.state_dict()), list(policy.state_dict()))
        count = sum(type(m) is Gemma4RMSNorm for m in old.text_model.modules())
        self.assertEqual(sum(type(m) is candidate.RecomputedRMSNorm for m in policy.text_model.modules()), count)
        self.assertEqual(sum(type(m) is Gemma4RMSNorm for m in policy.text_model.modules()), 0)
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        self.assertTrue(all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()))
        self.assertEqual({name for name,p in old.named_parameters() if p.requires_grad},
                         {name for name,p in policy.named_parameters() if p.requires_grad})
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
