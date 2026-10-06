"""32k input gates and the actual BF16 attention selection, without CUDA."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import qat_bf16_recomputed_policy_v2 as factory
import qat_bf16_recomputed_replay_binding_v2 as binding
import qat_recomputed_serial_update_v3 as learner
from grpo_workstation_lab.tests import test_qat_recomputed_serial_update_v1 as fixtures


class CompetitionTrainingTests(unittest.TestCase):
    def test_combined_boundary_passes_and_one_extra_token_rejects(self):
        records = fixtures.RecomputedSerialUpdate().records()
        record = records[0]
        record["segments"][0].update(input_ids=[2] * 32768,
            action_mask=[False] * 16384 + [True] * 16384,
            old_logprobs=[None] * 16384 + [-1.] * 16384)
        record["request_token_counts"][0] = {"input_tokens": 16384, "output_tokens": 16384}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            path.write_text(json.dumps(records))
            self.assertEqual(len(learner.validate_rollouts(path, "base", "a" * 64, 32768)), 6)
            record["segments"][0]["input_ids"].append(2)
            record["segments"][0]["action_mask"].append(True)
            record["segments"][0]["old_logprobs"].append(-1.)
            record["request_token_counts"][0]["output_tokens"] += 1
            path.write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, "combined training ceiling"):
                learner.validate_rollouts(path, "base", "a" * 64, 32768)
        with self.assertRaisesRegex(ValueError, "32768 combined"):
            learner.validate_rollouts(Path("unused"), "base", "a" * 64, 65536)

    def test_cli_rejects_64k_before_reading_inputs_or_loading_values(self):
        with patch.object(sys, "argv", ["learner", "--rollouts", "missing",
            "--provenance", "missing", "--output", "unused", "--policy-version", "base",
            "--next-policy-version", "u1", "--base-sha256", "a" * 64,
            "--maximum-segment-tokens", "65536"]):
            with self.assertRaises(SystemExit) as caught:
                learner.main()
            self.assertEqual(caught.exception.code, 2)
        self.assertFalse(torch.cuda.is_initialized())

    def test_real_meta_factory_matches_replay_and_learner(self):
        self.assertIs(learner.factory, factory)
        policy = factory.make_policy(learner.BASE)
        facts = binding.facts(policy)
        self.assertEqual(facts["selected_attention_backend"], "gemma_tiled_efficient_training_v2")
        self.assertEqual(facts["lora_rank"], 32)
        self.assertEqual(facts["adapter_dtype"], "bfloat16")
        self.assertTrue(all(p.is_meta for p in policy.parameters()))
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        policy.config._attn_implementation = "gemma_tiled_efficient_training_v1"
        with self.assertRaisesRegex(ValueError, "selection differs"):
            binding.facts(policy)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
