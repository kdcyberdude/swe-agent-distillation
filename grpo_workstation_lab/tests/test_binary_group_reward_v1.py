"""Primary binary verifier reward and segmented group accounting."""

import importlib.util
import math
from pathlib import Path
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "adapters/binary_group_reward_v1.py"
SPEC = importlib.util.spec_from_file_location("binary_group_reward_v1", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def group(outcomes=(True, False, True, False, False, False)):
    rows = []
    for index, resolved in enumerate(outcomes):
        verification = ({"resolved": True, "failure_stage": None, "pytest_exit_code": 0}
                        if resolved else
                        {"resolved": False, "failure_stage": "pytest", "pytest_exit_code": 1})
        rows.append({"result": {"status": "complete", "instance_id": "fastapi_14301",
                                "snapshot_head": "snapshot-a", "policy_version": "base",
                                "policy_checkpoint": "checkpoint-a", "rollout_id": f"attempt-{index}",
                                "grader_version": "v5", "grader_image_id": "image-a",
                                "verification": verification},
                     "segments": [{"action_count": 3}]})
    return rows


class BinaryGroupRewardTests(unittest.TestCase):
    def test_mixed_binary_rewards_use_population_std(self):
        result = MODULE.score_group(group())
        expected_std = math.sqrt(2 / 9)
        self.assertAlmostEqual(result["reward_mean"], 1 / 3)
        self.assertAlmostEqual(result["reward_population_std"], expected_std)
        self.assertEqual([row["reward"] for row in result["attempts"]],
                         [1, 0, 1, 0, 0, 0])
        self.assertAlmostEqual(result["attempts"][0]["advantage"], (2 / 3) / expected_std)
        self.assertAlmostEqual(result["attempts"][1]["advantage"], (-1 / 3) / expected_std)
        self.assertTrue(result["update_allowed"])
        self.assertEqual(result["reward_source"], "grader:v5:image-a:binary_resolved_v1")

    def test_all_zero_and_all_one_record_no_update(self):
        for resolved in (False, True):
            with self.subTest(resolved=resolved):
                result = MODULE.score_group(group((resolved,) * 6))
                self.assertTrue(result["zero_variance"])
                self.assertFalse(result["update_allowed"])
                self.assertEqual(result["reward_population_std"], 0)
                self.assertEqual([row["advantage"] for row in result["attempts"]], [0] * 6)

    def test_missing_or_duplicate_attempt_rejected(self):
        with self.assertRaisesRegex(ValueError, "exactly six"):
            MODULE.score_group(group()[:-1])
        rows = group()
        rows[-1]["result"]["rollout_id"] = rows[0]["result"]["rollout_id"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            MODULE.score_group(rows)

    def test_incomplete_and_infrastructure_outcomes_rejected(self):
        cases = [
            {"status": "timeout"},
            {"verification": {"resolved": False, "failure_stage": "test_patch_apply"}},
            {"verification": {"resolved": False, "failure_stage": "pytest", "pytest_exit_code": 2}},
            {"verification": {"resolved": False, "failure_stage": None, "pytest_exit_code": None}},
            {"verification": {"resolved": 0, "failure_stage": "pytest", "pytest_exit_code": 1}},
        ]
        for changed in cases:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                rows = group()
                rows[0]["result"].update(changed)
                MODULE.score_group(rows)

    def test_patch_apply_is_completed_task_failure(self):
        rows = group()
        rows[0]["result"]["verification"] = {
            "resolved": False, "failure_stage": "agent_patch_apply", "pytest_exit_code": None}
        self.assertEqual(MODULE.score_group(rows)["attempts"][0]["reward"], 0)

    def test_segment_sharing_preserves_one_episode_weight(self):
        rows = group()
        rows[0]["segments"] = [{"action_count": 1}, {"action_count": 3}, {"action_count": 8}]
        scored = MODULE.score_group(rows)["attempts"]
        weights = [segment["weight"] for segment in scored[0]["segments"]]
        self.assertEqual(weights, [1 / 72, 3 / 72, 8 / 72])
        self.assertAlmostEqual(sum(weights), 1 / 6)
        self.assertEqual({segment["advantage"] for segment in scored[0]["segments"]},
                         {scored[0]["advantage"]})
        self.assertAlmostEqual(sum(segment["weight"] for row in scored for segment in row["segments"]), 1)
        self.assertAlmostEqual(sum(s["advantage"] * s["weight"] for s in scored[0]["segments"]),
                               scored[0]["advantage"] / 6)

    def test_group_and_policy_drift_rejected(self):
        for field, changed in (("instance_id", "rich_3882"),
                               ("snapshot_head", "snapshot-b"),
                               ("policy_version", "updated"),
                               ("policy_checkpoint", "checkpoint-b"),
                               ("grader_image_id", "image-b")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "drift"):
                rows = group()
                rows[-1]["result"][field] = changed
                MODULE.score_group(rows)


if __name__ == "__main__":
    unittest.main()
