"""Meta topology and tiny CPU native scoring/objective evidence only."""
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from transformers import AutoConfig
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

import e2b_grpo_native_v1 as native

torch.set_num_threads(2)


def full_stub(config, device):
    with torch.device(device):
        text = Gemma4TextModel(config).to(dtype=torch.bfloat16)
        model = nn.Module()
        model.model = nn.Module()
        model.model.language_model = text
        model.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, dtype=torch.bfloat16)
        model.lm_head.weight = text.embed_tokens.weight
    return model


def segment(mask=(False, False, True, False, True, False, True)):
    return native.objective.Segment.from_dict({"input_ids": [1, 2, 3, 4, 5, 6, 2],
        "action_mask": mask, "old_logprobs": [-2. if active else None for active in mask],
        "resum_segment_index": 1})


class ScoringFixture(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(19)
        self.states = nn.Parameter(torch.randn(7, 3, dtype=torch.bfloat16) * 7)
        self.lm_head = nn.Linear(3, 7, bias=False, dtype=torch.bfloat16)
        self.config = SimpleNamespace(final_logit_softcapping=4.)

    def forward(self, ids):
        return self.states.unsqueeze(0)


class NativeE2BTests(unittest.TestCase):
    def test_actual_config_meta_topology_frozen_base_and_unchanged_shared_ple(self):
        config = AutoConfig.from_pretrained(native.BASE, local_files_only=True).text_config
        config._attn_implementation = "eager"
        model = full_stub(config, "meta")
        text, embedding = model.model.language_model, model.model.language_model.embed_tokens_per_layer.weight
        q_norm = text.layers[0].self_attn.q_norm
        with patch("transformers.Gemma4ForConditionalGeneration.from_pretrained", return_value=model) as loader:
            policy = native.make_policy(device="meta")
        self.assertEqual(loader.call_args.kwargs["attn_implementation"], "eager")
        self.assertEqual(loader.call_args.kwargs["dtype"], torch.bfloat16)
        self.assertTrue(loader.call_args.kwargs["local_files_only"])
        self.assertIs(policy.text_model, text)
        self.assertIs(policy.text_model.embed_tokens_per_layer.weight, embedding)
        self.assertIs(policy.text_model.layers[0].self_attn.q_norm, q_norm)
        self.assertIs(policy.lm_head.weight, text.embed_tokens.weight)
        self.assertEqual(sum(x.endswith("q_proj") for x in policy.adapter_target_names), 35)
        self.assertEqual(sum(x.endswith("v_proj") for x in policy.adapter_target_names), 15)
        self.assertTrue(all(not hasattr(layer.self_attn, "v_proj") for layer in text.layers[15:]))
        self.assertEqual(text.layers[15].mlp.intermediate_size, 12288)
        self.assertTrue(text.gradient_checkpointing)
        self.assertFalse(text.config.use_cache)
        self.assertTrue(policy.training and text.training)
        self.assertTrue(all(p.device.type == "meta" for p in policy.parameters()))
        trainable = [(name, p) for name, p in policy.named_parameters() if p.requires_grad]
        self.assertEqual(len(trainable), 100)
        self.assertTrue(all("lora_" in name and p.dtype == torch.bfloat16 for name, p in trainable))
        self.assertFalse(embedding.requires_grad)
        self.assertEqual([layer.self_attn.q_proj.lora_B.out_features for layer in text.layers],
                         [4096 if kind == "full_attention" else 2048 for kind in config.layer_types])
        self.assertFalse(torch.cuda.is_initialized())

    def test_selected_masks_shift_bf16_softcap_and_gradients(self):
        policy, item = ScoringFixture(), segment()
        masks_before, old_before = item.action_mask, item.old_logprobs
        actual = native.score_selected_actions(policy, item, chunk_size=2)
        positions = torch.tensor([2, 4, 6])
        logits = policy.lm_head(policy.states.index_select(0, positions - 1))
        expected = torch.log_softmax((torch.tanh(logits / 4.) * 4.).float(), -1).gather(
            -1, torch.tensor(item.input_ids).index_select(0, positions).unsqueeze(-1)).squeeze(-1)
        self.assertTrue(torch.equal(actual, expected))
        generic = native.objective.selected_logprobs(policy.states, policy.lm_head,
            torch.tensor(item.input_ids), positions, chunk_size=2, softcap=4.)
        self.assertGreater(float((generic - actual).abs().max()), 1e-5)
        actual.sum().backward()
        actual_gradient = policy.states.grad.clone()
        policy.zero_grad(set_to_none=True)
        expected.sum().backward()
        self.assertTrue(torch.equal(actual_gradient, policy.states.grad))
        self.assertEqual(item.action_mask, masks_before)
        self.assertEqual(item.old_logprobs, old_before)
        self.assertTrue(torch.all(actual_gradient[[0, 2, 4, 6]] == 0))

    def test_interval_objective_reuses_helpers_and_population_advantages(self):
        policy, item = ScoringFixture(), segment()
        current = native.score_selected_actions(policy, item)
        expected = native.objective.clipped_grpo_loss(current, torch.tensor([-2.] * 3),
            -.75, clip_epsilon=.2) / 12
        actual = native.segment_loss(policy, item, -.75, compaction_action_count=6, compaction_count=2)
        self.assertTrue(torch.equal(actual, expected))
        groups = [SimpleNamespace(task_id="task", rollout_id=str(i), reward=float(i == 0), segments=(item, item)) for i in range(6)]
        advantages = native.objective.rollout_advantages(groups)
        self.assertAlmostEqual(advantages[("task", "0")], math.sqrt(5))
        self.assertAlmostEqual(advantages[("task", "1")], -1/math.sqrt(5))
        denominators, intervals = native.objective.compaction_denominators(groups)
        self.assertEqual(intervals, 6)
        self.assertEqual(set(denominators.values()), {6})
        for group in groups:
            group.reward = 0.
        self.assertEqual(set(native.objective.rollout_advantages(groups).values()), {0.})
        with self.assertRaisesRegex(ValueError, "denominators"):
            native.segment_loss(policy, item, 1., compaction_action_count=2, compaction_count=1)

    def test_wrong_base_and_first_token_action_rejected_without_weight_load(self):
        with patch("transformers.Gemma4ForConditionalGeneration.from_pretrained") as loader:
            with self.assertRaisesRegex(ValueError, "E2B base"):
                native.make_policy(native.ROOT / "models/gemma-4-31b-it-qat-w4a16-ct", device="cpu")
            loader.assert_not_called()
        bad = SimpleNamespace(input_ids=(1, 2), action_mask=(True, False),
            old_logprobs=(-1., None), resum_segment_index=0)
        with self.assertRaisesRegex(ValueError, "first token"):
            native.score_selected_actions(ScoringFixture(), bad)

    def test_tiny_native_shared_kv_ple_checkpoint_backward_and_seed(self):
        original = json.loads((native.BASE / "config.json").read_text())["text_config"]
        tiny = {**original, "hidden_size": 16, "head_dim": 4, "global_head_dim": 8,
                "num_attention_heads": 2, "intermediate_size": 16, "hidden_size_per_layer_input": 2,
                "vocab_size": 32, "vocab_size_per_layer_input": 32}
        config = Gemma4TextConfig(**tiny)
        config._attn_implementation = "eager"
        torch.manual_seed(13)
        model = full_stub(config, "cpu")
        with patch("transformers.Gemma4ForConditionalGeneration.from_pretrained", return_value=model):
            policy = native.make_policy(device="cpu")
        first = {name: parameter.detach().clone() for name, parameter in policy.named_parameters() if "lora_A" in name}
        torch.manual_seed(13)
        duplicate = full_stub(copy.deepcopy(config), "cpu")
        with patch("transformers.Gemma4ForConditionalGeneration.from_pretrained", return_value=duplicate):
            duplicate_policy = native.make_policy(device="cpu")
        self.assertTrue(all(torch.equal(first[name], parameter) for name, parameter in duplicate_policy.named_parameters() if name in first))
        loss = native.segment_loss(policy, segment(), 1., compaction_action_count=3, compaction_count=1, chunk_size=2)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(parameter.grad is not None and torch.count_nonzero(parameter.grad) for name, parameter in policy.named_parameters() if "lora_B" in name))
        self.assertTrue(all(parameter.grad is None for parameter in policy.parameters() if not parameter.requires_grad))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main(verbosity=2)
