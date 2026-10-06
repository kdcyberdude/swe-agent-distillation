"""CPU-only source-bound learner handoff contract tests."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
sys.path.insert(0, str(LAB / "tests"))

import group_rollout_real5_v1 as controller
import real5_binary_learner_handoff_v1 as handoff
from test_real5_binary_reward_bridge_v1 import BridgeTests


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.fixture = BridgeTests("test_mixed_group_joins_real_masks_and_binary_outcomes")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.source_sha = handoff.MODEL_DIGEST.read_text().split()[0]

    def build(self):
        scored = self.fixture.score()
        with mock.patch.object(handoff.bridge, "score_complete_group", return_value=scored):
            return handoff.build_dry_run(self.fixture.group_path, source_sha256=self.source_sha)

    def test_original_segments_and_binary_episode_weights_match_learner_schema(self):
        records, proof = self.build()
        self.assertEqual(len(records), 6)
        self.assertEqual([r["reward"] for r in records], [1, 1, 0, 0, 0, 0])
        self.assertEqual(records[0]["segments"][0], {
            "input_ids": [10, 11, 20], "action_mask": [False, False, True],
            "old_logprobs": [None, None, -0.2], "resum_segment_index": 0})
        self.assertEqual(records[0]["segments"][1]["resum_segment_index"], 0)
        self.assertEqual(records[0]["segments"][1]["input_ids"], [11, 12, 21, 21])
        self.assertEqual(proof["reward_variance"], 2 / 9)
        self.assertTrue(proof["binary_gradient_signal_present"])
        self.assertTrue(proof["learner_short_context_shape_ok"])
        self.assertFalse(proof["learner_compatible"])
        self.assertFalse(proof["optimizer_admission"])
        self.assertFalse(proof["optimizer_step_allowed"])
        self.assertFalse(proof["scheduler_step_allowed"])
        self.assertFalse(proof["policy_version_step_allowed"])
        self.assertEqual(handoff.learner.resum.rollout_advantages([
            handoff.learner.resum.Rollout.from_dict(r) for r in records
        ])[records[0]["task_id"], records[0]["rollout_id"]],
            self.fixture.score()["attempts"][0]["advantage"])

    def test_nonadmissible_artifact_cannot_pass_existing_updater(self):
        records, proof = self.build()
        output = Path(tempfile.mkdtemp()) / "handoff"
        self.addCleanup(lambda: __import__("shutil").rmtree(output.parent))
        handoff.write_dry_run(output, records, proof)
        self.assertEqual(json.loads((output / handoff.OUTPUT_NAME).read_text()), records)
        self.assertEqual(handoff._sha(output / handoff.OUTPUT_NAME), proof["output_sha256"])
        with self.assertRaisesRegex(ValueError, "evaluation record only"):
            handoff.learner.verify_preparation(
                output / handoff.OUTPUT_NAME, output / handoff.PROOF_NAME, self.source_sha)
        with self.assertRaises(FileExistsError):
            handoff.write_dry_run(output, records, proof)

    def test_zero_variance_never_advances_training_state(self):
        for i, result in enumerate(self.fixture.results):
            result["verification"] = {"resolved": False, "failure_stage": "pytest",
                                      "pytest_exit_code": 1}
            run = self.fixture.group_dir / f"attempt_{i:02d}_seed_{controller.SEEDS[i]}"
            (run / "result.json").write_text(json.dumps(result))
            self.fixture.manifest["attempts"][i]["resolved"] = False
        self.fixture.save()
        records, proof = self.build()
        self.assertEqual([r["reward"] for r in records], [0] * 6)
        self.assertTrue(proof["zero_variance"])
        self.assertFalse(proof["binary_gradient_signal_present"])
        self.assertFalse(proof["optimizer_step_allowed"])
        self.assertFalse(proof["scheduler_step_allowed"])
        self.assertFalse(proof["policy_version_step_allowed"])
        self.assertEqual(proof["next_action"], "retain_zero_variance_baseline_no_update")

    def test_capture_mutation_after_bridge_scoring_rejected(self):
        scored = self.fixture.score()
        run = self.fixture.group_dir / f"attempt_00_seed_{controller.SEEDS[0]}"
        calls = run / "training_calls.jsonl"
        calls.write_text(calls.read_text().replace("-0.2", "-0.3"))
        with mock.patch.object(handoff.bridge, "score_complete_group", return_value=scored):
            with self.assertRaisesRegex(ValueError, "source changed"):
                handoff.build_dry_run(self.fixture.group_path, source_sha256=self.source_sha)

    def test_over_8192_segment_is_preserved_and_marked_blocked(self):
        run = self.fixture.group_dir / f"attempt_00_seed_{controller.SEEDS[0]}"
        request_file = run / "context_requests.jsonl"
        call_file = run / "training_calls.jsonl"
        requests = [json.loads(row) for row in request_file.read_text().splitlines()]
        calls = [json.loads(row) for row in call_file.read_text().splitlines()]
        original_prompt = list(range(8192))
        requests[0]["input_token_ids"] = original_prompt
        calls[0]["prompt_token_ids"] = original_prompt
        request_file.write_text("".join(json.dumps(row) + "\n" for row in requests))
        call_file.write_text("".join(json.dumps(row) + "\n" for row in calls))
        records, proof = self.build()
        self.assertEqual(records[0]["segments"][0]["input_ids"][:8192], original_prompt)
        self.assertEqual(len(records[0]["segments"][0]["input_ids"]), 8193)
        self.assertFalse(proof["learner_short_context_shape_ok"])
        self.assertEqual(proof["longest_segment_tokens"], 8193)
        self.assertFalse(proof["optimizer_admission"])

    def test_model_digest_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "source digest differs"):
            handoff.build_dry_run(self.fixture.group_path, source_sha256="0" * 64)


if __name__ == "__main__":
    unittest.main()
