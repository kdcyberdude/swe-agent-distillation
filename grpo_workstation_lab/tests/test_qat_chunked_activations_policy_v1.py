"""CPU original-function/state/gradient checks; no real checkpoint values."""

import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_chunked_activations_policy_v1 as candidate
from qat_tiled_policy_v1 import make_tiled_policy
import grpo_workstation_lab.tests.test_qat_tiled_policy_v1 as fixture_module
import grpo_workstation_lab.tests.test_qat_chunked_qv_policy_v1 as previous_tests


class ChunkedActivations(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture_module.TiledPolicyEntries()
        self.fixture.setUp()

    def test_real_meta_state_and_local_attention_function_binding(self):
        policy = make_tiled_policy(LAB.parent / "models/gemma-4-31b-it-qat-w4a16-ct")
        names = {name: id(p) for name, p in policy.named_parameters()}
        keys = set(policy.state_dict())
        original = type(policy.text_model.layers[0].self_attn).forward
        candidate.chunk_policy_activations(policy)
        self.assertEqual(names, {name: id(p) for name, p in policy.named_parameters()})
        self.assertEqual(keys, set(policy.state_dict()))
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        for layer in policy.text_model.layers:
            self.assertIsInstance(layer.mlp, candidate.ChunkedMLP)
            changed = layer.self_attn.forward.__func__
            self.assertIs(changed.__code__, original.__code__)
            self.assertIs(changed.__defaults__, original.__defaults__)
            self.assertIs(changed.__globals__["apply_rotary_pos_emb"], candidate.chunked_rotary)
            self.assertEqual(set(changed.__globals__), set(original.__globals__))
            for name, value in original.__globals__.items():
                if name != "apply_rotary_pos_emb":
                    self.assertIs(changed.__globals__[name], value, name)
        self.assertIs(original.__globals__["apply_rotary_pos_emb"], gemma.apply_rotary_pos_emb)
        self.assertTrue(all(p.is_meta for p in policy.parameters()))
        self.assertFalse(torch.cuda.is_initialized())

    def test_original_mlp_output_and_input_gradient(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                original = self.fixture.tiny_policy().text_model.layers[1].mlp.to(dtype=dtype)
                reference = copy.deepcopy(original)
                chunked = candidate.ChunkedMLP(original)
                x = torch.randn(1, 65, 16, dtype=dtype, requires_grad=True)
                reference_x = x.detach().clone().requires_grad_()
                with patch.object(candidate, "TOKEN_CHUNK", 17):
                    got = chunked(x)
                want = reference(reference_x)
                tolerance = 2e-6 if dtype == torch.float32 else .008
                torch.testing.assert_close(got, want, atol=tolerance, rtol=tolerance)
                upstream = torch.randn_like(got)
                got.backward(upstream)
                want.backward(upstream)
                torch.testing.assert_close(x.grad, reference_x.grad, atol=tolerance, rtol=tolerance)
                self.assertTrue(all(p.grad is None for p in chunked.parameters()))

    def test_original_rotary_exact_outputs_and_input_gradient(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.randn(1, 65, 4, 8, dtype=dtype, requires_grad=True)
                reference_x = x.detach().clone().requires_grad_()
                cos, sin = [torch.randn(1, 65, 8, dtype=dtype) for _ in range(2)]
                with patch.object(candidate, "TOKEN_CHUNK", 17):
                    got = candidate.chunked_rotary(x, cos, sin, unsqueeze_dim=2)
                want = gemma.apply_rotary_pos_emb(reference_x, cos, sin, unsqueeze_dim=2)
                torch.testing.assert_close(got, want, atol=0, rtol=0)
                upstream = torch.randn_like(got)
                got.backward(upstream)
                want.backward(upstream)
                torch.testing.assert_close(x.grad, reference_x.grad, atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "sequence-aligned"):
            candidate.chunked_rotary(x, cos, sin)

    def test_actual_replay_and_checkpointed_loss_against_unchunked_reference(self):
        with patch.object(previous_tests.candidate, "chunk_policy_qv", candidate.chunk_policy_activations):
            previous_tests.ChunkedQV.test_actual_replay_and_checkpointed_compacted_loss_against_unchunked_policy(self)


if __name__ == "__main__":
    unittest.main()
