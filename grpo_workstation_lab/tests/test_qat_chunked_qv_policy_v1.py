"""CPU parameter/state/gradient and learner integration; no real QAT kernel."""

import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_chunked_qv_policy_v1 as candidate
from qat_tiled_policy_v1 import make_tiled_policy
import grpo_workstation_lab.tests.test_qat_tiled_policy_v1 as fixture_module
import qat_full_update as updater
import replay_v3_first as replay


class ChunkedQV(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture_module.TiledPolicyEntries()
        self.fixture.setUp()

    def test_real_meta_state_keys_and_parameter_identity_are_preserved(self):
        policy = make_tiled_policy(LAB.parent / "models/gemma-4-31b-it-qat-w4a16-ct")
        names = {name: id(value) for name, value in policy.named_parameters()}
        keys = set(policy.state_dict())
        candidate.chunk_policy_qv(policy)
        self.assertEqual(names, {name: id(value) for name, value in policy.named_parameters()})
        self.assertEqual(keys, set(policy.state_dict()))
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        self.assertTrue(all(p.is_meta for p in policy.parameters()))
        self.assertEqual(sum(isinstance(l.self_attn.q_proj, candidate.ChunkedLoRA)
                             for l in policy.text_model.layers), 60)
        self.assertEqual(sum(isinstance(l.self_attn.v_proj, candidate.ChunkedLoRA)
                             for l in policy.text_model.layers), 50)
        self.assertEqual(sum(isinstance(l.self_attn.q_norm, candidate.ChunkedQNorm)
                             for l in policy.text_model.layers), 60)
        self.assertFalse(torch.cuda.is_initialized())

    def test_original_lora_formula_outputs_input_and_adapter_gradients(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                original = self.fixture.tiny_policy().text_model.layers[1].self_attn.q_proj
                original.base_layer.to(dtype=dtype)
                reference = copy.deepcopy(original)
                chunked = candidate.ChunkedLoRA(original)
                inputs = torch.randn(1, 65, 16, dtype=dtype, requires_grad=True)
                reference_inputs = inputs.detach().clone().requires_grad_()
                with patch.object(candidate, "TOKEN_CHUNK", 17):
                    got = chunked(inputs)
                want = reference(reference_inputs)
                tolerance = 2e-6 if dtype == torch.float32 else .008
                torch.testing.assert_close(got, want, atol=tolerance, rtol=tolerance)
                upstream = torch.randn_like(got)
                got.backward(upstream)
                want.backward(upstream)
                torch.testing.assert_close(inputs.grad, reference_inputs.grad, atol=tolerance, rtol=tolerance)
                for (name, value), (other_name, other) in zip(chunked.named_parameters(), reference.named_parameters()):
                    self.assertEqual(name, other_name)
                    if value.requires_grad:
                        self.assertTrue(torch.isfinite(value.grad).all())
                        torch.testing.assert_close(value.grad, other.grad, atol=tolerance, rtol=tolerance)
                    else:
                        self.assertIsNone(value.grad)

    def test_original_q_norm_outputs_and_input_gradients(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                original = self.fixture.tiny_policy().text_model.layers[1].self_attn.q_norm
                original.to(dtype=dtype)
                reference = copy.deepcopy(original)
                chunked = candidate.ChunkedQNorm(original)
                inputs = torch.randn(1, 65, 4, 8, dtype=dtype, requires_grad=True)
                reference_inputs = inputs.detach().clone().requires_grad_()
                with patch.object(candidate, "TOKEN_CHUNK", 17):
                    got = chunked(inputs)
                want = reference(reference_inputs)
                torch.testing.assert_close(got, want, atol=0, rtol=0)
                upstream = torch.randn_like(got)
                got.backward(upstream)
                want.backward(upstream)
                tolerance = 8 * torch.finfo(torch.float32).eps if dtype == torch.float32 else 0
                torch.testing.assert_close(inputs.grad, reference_inputs.grad, atol=tolerance, rtol=tolerance)
                self.assertIsNone(chunked.weight.grad)

    def test_actual_replay_and_checkpointed_compacted_loss_against_unchunked_policy(self):
        reference = self.fixture.tiny_policy()
        reference.config._attn_implementation = "sdpa"
        policy = copy.deepcopy(reference)
        policy.config._attn_implementation = "gemma_tiled_efficient_training_v1"
        candidate.chunk_policy_qv(policy)
        ids = torch.arange(1027) % 39 + 1
        positions = torch.tensor([5, 19, 1023, 1024, 1026])
        for model in (policy, reference):
            model.eval()
        with torch.no_grad():
            want = self.fixture.full_vocab_reference(reference, ids, positions)
            with patch.object(torch.nn.functional, "scaled_dot_product_attention", self.fixture.cpu_primitive):
                got = replay.score(policy, ids, positions, updater.resum)
        torch.testing.assert_close(torch.tensor(got), want, atol=2e-6, rtol=2e-6)
        old = want - torch.tensor([.7, .95, 1.05, 1.3, 1.1]).log()
        active = set(positions.tolist())
        lookup = dict(zip(positions.tolist(), old.tolist()))
        segment = updater.resum.Segment(tuple(ids.tolist()), tuple(i in active for i in range(len(ids))),
            tuple(lookup.get(i) for i in range(len(ids))), 1)
        rollout = updater.resum.Rollout("fixture", "fixture", "base", "fixture", "fixture",
            "fixture", "a" * 64, 1, "fixture", (segment,))
        for model in (policy, reference):
            model.train()
            model.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for advantage in (.7, -.7):
            with self.subTest(advantage=advantage):
                policy.zero_grad(set_to_none=True)
                reference.zero_grad(set_to_none=True)
                scores = self.fixture.full_vocab_reference(reference, ids, positions)
                ratio = (scores - old).exp()
                expected = -torch.minimum(ratio * advantage,
                    ratio.clamp(.8, 1.2) * advantage).sum() / 30
                with patch.object(torch.nn.functional, "scaled_dot_product_attention", self.fixture.cpu_primitive):
                    actual = updater.episode_segment_loss(policy, rollout, segment, advantage, "cpu")
                    actual.backward()
                with sdpa_kernel(backends=[SDPBackend.MATH]):
                    expected.backward()
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
                nonzero = False
                for (name, value), (other_name, other) in zip(policy.named_parameters(), reference.named_parameters()):
                    self.assertEqual(name, other_name)
                    if value.requires_grad:
                        self.assertTrue(torch.isfinite(value.grad).all(), name)
                        torch.testing.assert_close(value.grad, other.grad, atol=3e-6, rtol=3e-5, msg=name)
                        nonzero |= bool(value.grad.abs().max() > 0)
                    else:
                        self.assertIsNone(value.grad, name)
                self.assertTrue(nonzero)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
