"""CPU state, nested-backward and actual loss checks; no real checkpoint values."""

import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_chunked_activations_policy_v1 as chunks
import qat_recomputed_mlp_policy_v1 as candidate
import qat_full_update as updater
import grpo_workstation_lab.tests.test_qat_tiled_policy_v1 as fixtures


class RecomputedMLP(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.TiledPolicyEntries()
        self.fixture.setUp()

    def test_meta_state_parameter_identities_and_original_mlp_bytecode(self):
        policy = chunks.make_chunked_activations_policy(LAB.parent / "models/gemma-4-31b-it-qat-w4a16-ct")
        names = {name: id(value) for name, value in policy.named_parameters()}
        keys = set(policy.state_dict())
        original = policy.text_model.layers[0].mlp._original_forward
        candidate.recompute_policy_mlp(policy)
        self.assertEqual(names, {name: id(value) for name, value in policy.named_parameters()})
        self.assertEqual(keys, set(policy.state_dict()))
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        self.assertTrue(all(value.is_meta for value in policy.parameters()))
        for layer in policy.text_model.layers:
            self.assertIs(type(layer.mlp), candidate.RecomputedMLP)
            self.assertIs(layer.mlp._original_forward, original)
        with self.assertRaisesRegex(ValueError, "frozen chunked MLP"):
            candidate.recompute_policy_mlp(policy)
        self.assertFalse(torch.cuda.is_initialized())

    def test_original_chunks_exact_outputs_and_checkpointed_input_gradients(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                original = self.fixture.tiny_policy().text_model.layers[1].mlp.to(dtype=dtype)
                old = chunks.ChunkedMLP(original)
                new = candidate.RecomputedMLP(copy.deepcopy(old))
                source = torch.randn(1, 65, 16, dtype=dtype)
                upstream = torch.randn_like(source)
                for mode in ("gpu", "cpu"):
                    with self.subTest(storage=mode), patch.object(chunks, "TOKEN_CHUNK", 17):
                        x, y = [source.clone().requires_grad_() for _ in range(2)]
                        with updater.activation_storage_context(mode):
                            got = torch.utils.checkpoint.checkpoint(new, x, use_reentrant=False)
                            want = torch.utils.checkpoint.checkpoint(old, y, use_reentrant=False)
                        got.backward(upstream)
                        want.backward(upstream)
                        torch.testing.assert_close(got, want, atol=0, rtol=0)
                        torch.testing.assert_close(x.grad, y.grad, atol=0, rtol=0)
                        self.assertTrue(all(p.grad is None for p in new.parameters()))
                with torch.no_grad(), patch.object(chunks, "TOKEN_CHUNK", 17):
                    torch.testing.assert_close(new(source), old(source), atol=0, rtol=0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_segmented_loss_signed_adapter_gradients_with_cpu_storage(self):
        prior = chunks.chunk_policy_activations(self.fixture.tiny_policy())
        changed = candidate.recompute_policy_mlp(copy.deepcopy(prior))
        for policy in (prior, changed):
            policy.train()
            policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        ids = tuple((i % 39) + 1 for i in range(65))
        positions = torch.tensor([3, 31, 64])
        with torch.no_grad(), patch.object(torch.nn.functional, "scaled_dot_product_attention", self.fixture.cpu_primitive):
            scores = self.fixture.full_vocab_reference(prior, torch.tensor(ids), positions)
        old = scores.detach() - torch.tensor([.7, 1.05, 1.3]).log()
        lookup = dict(zip(positions.tolist(), old.tolist()))
        segment = updater.resum.Segment(ids, tuple(i in lookup for i in range(65)),
            tuple(lookup.get(i) for i in range(65)), 1)
        rollout = updater.resum.Rollout("synthetic", "synthetic", "base", "synthetic", "synthetic",
            "synthetic", "a" * 64, 1, "synthetic", (segment,))
        for advantage in (.7, -.7):
            with self.subTest(advantage=advantage), patch.object(chunks, "TOKEN_CHUNK", 17):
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
                        self.assertIsNotNone(y.grad)
                        self.assertTrue(torch.isfinite(y.grad).all(), name)
                        torch.testing.assert_close(x.grad, y.grad, atol=0, rtol=0, msg=name)
                        nonzero |= bool(y.grad.abs().max() > 0)
                self.assertTrue(nonzero)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
