"""Small contract checks for the optional verifier-count reward."""

import importlib.util
from pathlib import Path
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "adapters/graded_verifier_reward_v0.py"
SPEC = importlib.util.spec_from_file_location("graded_verifier_reward_v0", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def result(resolved=False, stage="pytest", exit_code=1):
    return {"status": "complete", "grader_version": "v5", "grader_image_id": "image-a",
            "verification": {"resolved": resolved, "failure_stage": stage,
                             "pytest_exit_code": exit_code}}


class RewardTests(unittest.TestCase):
    def test_pass_dominates_any_partial_failure(self):
        success = MODULE.reward(result(True, None, 0))
        failure = MODULE.reward(result(), "1 failed, 81 passed in 0.10s")
        self.assertEqual(success["reward"], 1.0)
        self.assertAlmostEqual(failure["reward"], 0.2 * 81 / 82)
        self.assertLess(failure["reward"], 0.2)
        self.assertEqual(failure["passed"], 81)

    def test_failed_test_count_can_break_all_failed_tie(self):
        a = MODULE.reward(result(), "==== 2 failed, 80 passed in 1.00s ====")
        b = MODULE.reward(result(), "==== 1 failed, 81 passed in 1.00s ====")
        self.assertGreater(b["reward"], a["reward"])

    def test_missing_counts_and_patch_apply_keep_binary_zero(self):
        self.assertEqual(MODULE.reward(result(), "interrupted")["reward"], 0.0)
        self.assertFalse(MODULE.reward(result(), "interrupted")["partial_available"])
        self.assertEqual(MODULE.reward(result(False, "agent_patch_apply", None))["reward"], 0.0)

    def test_infrastructure_or_missing_grader_is_rejected(self):
        with self.assertRaises(ValueError):
            MODULE.reward(result(False, "test_patch_apply", None))
        with self.assertRaises(ValueError):
            MODULE.reward(result(False, "pytest", 2))
        broken = result()
        del broken["grader_image_id"]
        with self.assertRaises(ValueError):
            MODULE.reward(broken)


if __name__ == "__main__":
    unittest.main()
