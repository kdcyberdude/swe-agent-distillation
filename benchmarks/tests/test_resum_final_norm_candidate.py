"""CPU checks for the unapplied final-norm checkpoint candidate."""

import sys
import unittest
from pathlib import Path

import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "patches"))
from resum_final_norm_candidate import CheckpointedFinalNorm


class FinalNormCandidateTests(unittest.TestCase):
    def test_forward_input_gradient_and_checkpoint_state_match(self):
        torch.manual_seed(991)
        baseline = Gemma4RMSNorm(16)
        candidate = CheckpointedFinalNorm(16)
        candidate.load_state_dict(baseline.state_dict(), strict=True)
        self.assertEqual(baseline.state_dict().keys(), candidate.state_dict().keys())
        baseline_input = torch.randn(2, 7, 16, requires_grad=True)
        candidate_input = baseline_input.detach().clone().requires_grad_(True)
        baseline_output = baseline(baseline_input)
        candidate_output = candidate(candidate_input)
        weight = torch.randn_like(baseline_output)
        (baseline_output * weight).sum().backward()
        (candidate_output * weight).sum().backward()
        torch.testing.assert_close(candidate_output, baseline_output, rtol=0, atol=0)
        torch.testing.assert_close(candidate_input.grad, baseline_input.grad, rtol=0, atol=0)
        torch.testing.assert_close(candidate.weight.grad, baseline.weight.grad, rtol=0, atol=0)

    def test_candidate_saves_fewer_activation_bytes(self):
        def counted_bytes(norm):
            total = 0
            def pack(tensor):
                nonlocal total
                total += tensor.numel() * tensor.element_size()
                return tensor.detach()
            x = torch.randn(1, 32, 16, requires_grad=True)
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                loss = norm(x).sum()
            loss.backward()
            return total

        baseline = Gemma4RMSNorm(16)
        candidate = CheckpointedFinalNorm(16)
        candidate.load_state_dict(baseline.state_dict(), strict=True)
        self.assertLess(counted_bytes(candidate), counted_bytes(baseline))


if __name__ == "__main__":
    unittest.main()
