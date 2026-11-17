"""Focused checks for validation-driven sampling."""

import unittest

from sample_epoch import make_probabilities, sample


class SamplingTests(unittest.TestCase):
    def test_weak_family_gains_probability_without_small_sample_overreaction(self):
        families = {"dependency_compatibility", "rendering_widgets", "general_repair"}
        base = make_probabilities(families, None)
        weak = make_probabilities(families, {"families": {
            "dependency_compatibility": {"attempts": 12, "passes": 0},
            "rendering_widgets": {"attempts": 12, "passes": 12}}})
        tiny = make_probabilities(families, {"families": {
            "dependency_compatibility": {"attempts": 1, "passes": 0},
            "rendering_widgets": {"attempts": 1, "passes": 1}}})
        self.assertGreater(weak["dependency_compatibility"], base["dependency_compatibility"])
        self.assertLess(abs(tiny["dependency_compatibility"] - base["dependency_compatibility"]),
                        abs(weak["dependency_compatibility"] - base["dependency_compatibility"]))
        self.assertAlmostEqual(sum(weak.values()), 1.0)

    def test_epoch_never_repeats_task_more_than_three_times(self):
        rows = [{"source": {"repo": "owner/repo", "task_text": str(i)},
                 "axes": {"family": "dependency_compatibility"}} for i in range(3)]
        selected, report = sample(rows, {"dependency_compatibility": 1.0}, size=20, seed=7)
        self.assertEqual(len(selected), 9)
        self.assertEqual(report["max_task_exposure"], 3)


if __name__ == "__main__":
    unittest.main()
