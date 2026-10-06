"""Actual learner entries with a tiny CPU Gemma; no real QAT/CUDA qualification."""

import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.gemma4.configuration_gemma4 import Gemma4Config, Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import gemma_tiled_efficient_training_v1 as tiled
from qat_tiled_policy_v1 import make_tiled_policy
import qat_full_update as updater
import replay_v3_first as replay

ORIGINAL_SDPA = torch.nn.functional.scaled_dot_product_attention


class TiledPolicyEntries(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(2026093031)
        self.calls = []
        self.assertFalse(torch.cuda.is_initialized())

    def cpu_primitive(self, q, k, v, **options):
        self.assertTrue(torch.backends.cuda.mem_efficient_sdp_enabled())
        self.assertFalse(torch.backends.cuda.math_sdp_enabled())
        self.assertFalse(torch.backends.cuda.flash_sdp_enabled())
        self.assertLessEqual(q.shape[2], tiled.QUERY_CHUNK)
        self.assertEqual(tuple(options["attn_mask"].shape), (1, 1, q.shape[2], k.shape[2]))
        self.calls.append((q.shape[2], k.shape[2]))
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            return ORIGINAL_SDPA(q, k, v, **options)

    def tiny_policy(self):
        config = Gemma4TextConfig(vocab_size=40, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=4, global_head_dim=8, num_global_key_value_heads=1,
            hidden_size_per_layer_input=0, layer_types=["sliding_attention", "full_attention"],
            sliding_window=1024, use_cache=False, pad_token_id=0, bos_token_id=2, eos_token_id=3,
            final_logit_softcapping=30.)
        with tempfile.TemporaryDirectory() as directory:
            Gemma4Config(text_config=config.to_dict()).save_pretrained(directory)
            policy = make_tiled_policy(Path(directory))
        # Only this synthetic tiny model is materialized. Base tensors come from
        # a separately initialized tiny HF model; the real checkpoint is untouched.
        config._attn_implementation = "sdpa"
        base = Gemma4TextModel(config).state_dict()
        policy.to_empty(device="cpu")
        policy.lm_head.weight = policy.text_model.embed_tokens.weight
        with torch.no_grad():
            for name, value in policy.state_dict().items():
                if name.endswith(("lora_A.weight", "lora_B.weight")):
                    value.normal_(0., .03)
                else:
                    key = ("embed_tokens.weight" if name == "lm_head.weight" else
                           name.removeprefix("text_model.").replace(".base_layer.", "."))
                    value.copy_(base[key])
        updater.resum.materialize_nonpersistent_buffers(policy, "cpu")
        return policy

    def full_vocab_reference(self, policy, ids, positions):
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            hidden = policy(ids.unsqueeze(0)).squeeze(0)
        logits = policy.lm_head(hidden).float()
        logits = 30 * torch.tanh(logits / 30)
        normalized = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        return normalized[positions - 1, ids[positions]]

    def test_real_qat_factory_keeps_meta_topology_rank32_and_tied_head(self):
        policy = make_tiled_policy(LAB.parent / "models/gemma-4-31b-it-qat-w4a16-ct")
        self.assertEqual(policy.config.hidden_size, 5376)
        self.assertEqual(len(policy.text_model.layers), 60)
        self.assertIs(policy.config, policy.text_model.config)
        self.assertEqual(policy.config._attn_implementation, tiled.NAME)
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        self.assertTrue(all(value.is_meta for value in policy.parameters()))
        for layer in policy.text_model.layers:
            for name in ("q_proj", "v_proj"):
                projection = getattr(layer.self_attn, name)
                if projection is None:
                    self.assertEqual(name, "v_proj")
                    self.assertTrue(layer.self_attn.use_alternative_attention)
                    continue
                self.assertEqual(projection.lora_A.weight.shape[0], 32)
                self.assertEqual(projection.lora_B.weight.shape[1], 32)
                self.assertEqual(projection.scaling, 2)
        for name, value in policy.named_parameters():
            self.assertEqual(value.requires_grad, name.endswith(("lora_A.weight", "lora_B.weight")))
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_replay_score_routes_tiled_despite_outer_math_context(self):
        policy = self.tiny_policy().eval()
        reference = copy.deepcopy(policy)
        reference.config._attn_implementation = "sdpa"
        ids = torch.arange(1027) % 39 + 1
        positions = torch.tensor([5, 19, 1023, 1024, 1026])
        with torch.no_grad():
            expected = self.full_vocab_reference(reference, ids, positions)
            with patch.object(torch.nn.functional, "scaled_dot_product_attention", self.cpu_primitive):
                actual = replay.score(policy, ids, positions, updater.resum)
        torch.testing.assert_close(torch.tensor(actual), expected, atol=2e-6, rtol=2e-6)
        self.assertEqual(self.calls, [(1024, 1024), (3, 1026), (1024, 1024), (3, 1027)])
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_compacted_segment_loss_and_rank32_gradients(self):
        policy = self.tiny_policy().train()
        reference = copy.deepcopy(policy)
        reference.config._attn_implementation = "sdpa"
        for model in (policy, reference):
            model.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        ids = torch.arange(1027) % 39 + 1
        positions = torch.tensor([5, 19, 1023, 1024, 1026])
        ratios = torch.tensor([.7, .95, 1.05, 1.3, 1.1])
        expected_scores = self.full_vocab_reference(reference, ids, positions)
        old_values = expected_scores.detach() - ratios.log()
        active = set(positions.tolist())
        lookup = dict(zip(positions.tolist(), old_values.tolist()))
        segment = updater.resum.Segment(tuple(ids.tolist()), tuple(i in active for i in range(len(ids))),
            tuple(lookup.get(i) for i in range(len(ids))), 1)
        rollout = updater.resum.Rollout("fixture", "fixture", "base", "fixture", "fixture",
            "fixture", "a" * 64, 1, "fixture", (segment,))
        self.assertEqual(rollout.action_count, 5)
        # Independent full-vocabulary reference and explicit clipped branches;
        # prompt/copied tokens never enter the action count or objective.
        for advantage in (.7, -.7):
            with self.subTest(advantage=advantage):
                policy.zero_grad(set_to_none=True)
                reference.zero_grad(set_to_none=True)
                expected_scores = self.full_vocab_reference(reference, ids, positions)
                ratio = (expected_scores - old_values).exp()
                expected = -torch.minimum(ratio * advantage,
                    ratio.clamp(.8, 1.2) * advantage).sum() / (6 * 5)
                with patch.object(torch.nn.functional, "scaled_dot_product_attention", self.cpu_primitive):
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
        self.assertGreater(len(self.calls), 8)  # includes nested backward recomputation
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
