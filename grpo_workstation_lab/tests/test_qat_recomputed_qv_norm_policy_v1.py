"""CPU nested q/v/norm checks, including frozen-input zero-adapter gradients."""

import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_chunked_activations_policy_v1 as activations
import qat_chunked_qv_policy_v1 as chunks
import qat_recomputed_mlp_policy_v1 as previous
import qat_recomputed_qv_norm_policy_v1 as candidate
import qat_full_update as updater
import grpo_workstation_lab.tests.test_qat_tiled_policy_v1 as fixtures


class RecomputedQVNorm(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.TiledPolicyEntries()
        self.fixture.setUp()

    def test_actual_meta_factory_state_parameter_identities_and_rank(self):
        policy = previous.make_recomputed_mlp_policy(LAB.parent / "models/gemma-4-31b-it-qat-w4a16-ct")
        ids = {name: id(p) for name, p in policy.named_parameters()}
        keys = set(policy.state_dict())
        original_projection = policy.text_model.layers[0].self_attn.q_proj._original_forward
        original_norm = policy.text_model.layers[0].self_attn.q_norm._original_forward
        candidate.recompute_policy_qv_norm(policy)
        self.assertEqual(ids, {name: id(p) for name, p in policy.named_parameters()})
        self.assertEqual(keys, set(policy.state_dict()))
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        self.assertTrue(all(p.is_meta for p in policy.parameters()))
        for layer in policy.text_model.layers:
            self.assertIs(type(layer.mlp), previous.RecomputedMLP)
            self.assertIs(type(layer.self_attn.q_norm), candidate.RecomputedQNorm)
            self.assertIs(layer.self_attn.q_norm._original_forward, original_norm)
            for name in ("q_proj", "v_proj"):
                projection = getattr(layer.self_attn, name)
                if projection is not None:
                    self.assertIs(type(projection), candidate.RecomputedLoRA)
                    self.assertIs(projection._original_forward, original_projection)
                    self.assertEqual(projection.lora_A.weight.shape[0], 32)
                    self.assertEqual(projection.scaling, 2)
        with self.assertRaisesRegex(ValueError, "frozen q/v"):
            candidate.recompute_policy_qv_norm(policy)
        self.assertFalse(torch.cuda.is_initialized())

    def test_lora_exact_zero_adapter_and_frozen_input_gradients(self):
        lora_type = type(self.fixture.tiny_policy().text_model.layers[0].self_attn.q_proj)
        for dtype in (torch.float32, torch.bfloat16):
            for input_grad in (False, True):
                original = lora_type(torch.nn.Linear(16, 32, bias=False))
                original.base_layer.to(dtype=dtype).requires_grad_(False)
                with torch.no_grad():
                    original.lora_B.weight.zero_()
                prior = chunks.ChunkedLoRA(original)
                changed = candidate.RecomputedLoRA(copy.deepcopy(prior))
                source = torch.randn(1, 65, 16, dtype=dtype)
                upstream = torch.randn(1, 65, 32, dtype=dtype)
                for mode in ("gpu", "cpu"):
                    with self.subTest(dtype=dtype, input_grad=input_grad, storage=mode), patch.object(chunks, "TOKEN_CHUNK", 17):
                        prior.zero_grad(set_to_none=True)
                        changed.zero_grad(set_to_none=True)
                        x, y = [source.clone().requires_grad_(input_grad) for _ in range(2)]
                        with updater.activation_storage_context(mode):
                            want = torch.utils.checkpoint.checkpoint(prior, x, use_reentrant=False)
                            got = torch.utils.checkpoint.checkpoint(changed, y, use_reentrant=False)
                        want.backward(upstream)
                        got.backward(upstream)
                        torch.testing.assert_close(got, want, atol=0, rtol=0)
                        if input_grad:
                            torch.testing.assert_close(y.grad, x.grad, atol=0, rtol=0)
                        else:
                            self.assertIsNone(y.grad)
                        for a, b in zip(prior.parameters(), changed.parameters()):
                            if a.requires_grad:
                                self.assertTrue(torch.isfinite(b.grad).all())
                                torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)
                            else:
                                self.assertIsNone(b.grad)
                        self.assertGreater(changed.lora_B.weight.grad.abs().max().item(), 0)
                        self.assertEqual(changed.lora_A.weight.grad.abs().max().item(), 0)
                with torch.no_grad(), patch.object(chunks, "TOKEN_CHUNK", 17):
                    torch.testing.assert_close(prior(source), changed(source), atol=0, rtol=0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_q_norm_exact_outputs_and_nested_checkpoint_input_gradient(self):
        for dtype in (torch.float32, torch.bfloat16):
            prior = chunks.ChunkedQNorm(Gemma4RMSNorm(8).to(dtype=dtype).requires_grad_(False))
            changed = candidate.RecomputedQNorm(copy.deepcopy(prior))
            source = torch.randn(1, 65, 4, 8, dtype=dtype)
            upstream = torch.randn_like(source)
            for mode in ("gpu", "cpu"):
                with self.subTest(dtype=dtype, storage=mode), patch.object(chunks, "TOKEN_CHUNK", 17):
                    x, y = [source.clone().requires_grad_() for _ in range(2)]
                    with updater.activation_storage_context(mode):
                        want = torch.utils.checkpoint.checkpoint(prior, x, use_reentrant=False)
                        got = torch.utils.checkpoint.checkpoint(changed, y, use_reentrant=False)
                    want.backward(upstream)
                    got.backward(upstream)
                    torch.testing.assert_close(got, want, atol=0, rtol=0)
                    torch.testing.assert_close(y.grad, x.grad, atol=0, rtol=0)
                    self.assertIsNone(changed.weight.grad)
            with torch.no_grad(), patch.object(chunks, "TOKEN_CHUNK", 17):
                torch.testing.assert_close(prior(source), changed(source), atol=0, rtol=0)

    def test_actual_signed_segment_loss_and_adapter_gradients_float32_and_bf16(self):
        for dtype in (torch.float32, torch.bfloat16):
            prior = previous.recompute_policy_mlp(activations.chunk_policy_activations(self.fixture.tiny_policy()))
            if dtype == torch.bfloat16:
                with torch.no_grad():
                    for p in prior.parameters():
                        if not p.requires_grad:
                            p.data = p.data.to(dtype)
            changed = candidate.recompute_policy_qv_norm(copy.deepcopy(prior))
            for policy in (prior, changed):
                policy.train()
                policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            ids = torch.arange(65) % 39 + 1
            positions = torch.tensor([3, 31, 64])
            with torch.no_grad(), patch.object(torch.nn.functional, "scaled_dot_product_attention", self.fixture.cpu_primitive):
                scores = self.fixture.full_vocab_reference(prior, ids, positions)
            old = scores.detach() - torch.tensor([.7, 1.05, 1.3]).log()
            lookup = dict(zip(positions.tolist(), old.tolist()))
            segment = updater.resum.Segment(tuple(ids.tolist()), tuple(i in lookup for i in range(65)),
                tuple(lookup.get(i) for i in range(65)), 1)
            rollout = updater.resum.Rollout("synthetic", "synthetic", "base", "synthetic", "synthetic",
                "synthetic", "a" * 64, 1, "synthetic", (segment,))
            for advantage in (.7, -.7):
                with self.subTest(dtype=dtype, advantage=advantage), patch.object(chunks, "TOKEN_CHUNK", 17), patch.object(activations, "TOKEN_CHUNK", 17):
                    losses = []
                    for policy in (prior, changed):
                        policy.zero_grad(set_to_none=True)
                        with patch.object(torch.nn.functional, "scaled_dot_product_attention", self.fixture.cpu_primitive):
                            with updater.activation_storage_context("cpu"):
                                loss = updater.episode_segment_loss(policy, rollout, segment, advantage, "cpu")
                            (loss * 6).backward()
                        updater.assert_frozen_base(policy)
                        losses.append(loss.detach())
                    torch.testing.assert_close(*losses, atol=0, rtol=0)
                    nonzero = False
                    for (name, x), (other_name, y) in zip(prior.named_parameters(), changed.named_parameters()):
                        self.assertEqual(name, other_name)
                        if x.requires_grad:
                            self.assertTrue(torch.isfinite(y.grad).all(), name)
                            torch.testing.assert_close(x.grad, y.grad, atol=0, rtol=0, msg=name)
                            nonzero |= bool(y.grad.abs().max() > 0)
                    self.assertTrue(nonzero)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
