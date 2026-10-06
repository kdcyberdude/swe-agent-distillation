"""Synthetic artifact checks for paired, compaction-stratified extension analysis."""

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.resum_48_paired_analysis import analyze


class PairedAnalysisTest(unittest.TestCase):
    def test_complete_triplets_only_and_compaction_strata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            index = root / "task_ids.json"
            index.write_text(json.dumps(["task_a", "task_b", "task_c"]))
            experiment = root / "extension"
            experiment.mkdir()
            arms = ("append262k", "recent32k", "summary32k")
            jobs = [{"task": task, "seed": 42, "arm": arm}
                    for task in ("task_a", "task_b", "task_c") for arm in arms]
            (experiment / "manifest.json").write_text(json.dumps({
                "experiment_id": "resum-48-v1", "plan": {"seeds": [42]}, "jobs": jobs}))
            grades = {"task_a": (False, False, True),
                      "task_b": (True, False, False),
                      "task_c": (True, True, True)}
            for task in grades:
                for arm, resolved in zip(arms, grades[task]):
                    if task == "task_c" and arm == "recent32k":
                        continue
                    directory = experiment / arm / task / "seed_42"
                    directory.mkdir(parents=True)
                    (directory / "result.json").write_text(json.dumps({
                        "status": "complete", "verification": {"resolved": resolved},
                        "context_management": {
                            "summary_count": 2 if task == "task_a" and arm == "summary32k" else 0,
                            "summary_input_tokens": 100 if arm == "summary32k" else 0,
                            "summary_output_tokens": 20 if arm == "summary32k" else 0},
                        "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
                        "elapsed_seconds": 30}))
            report = analyze(experiment, index)
            self.assertEqual(report["complete_episodes"], 8)
            self.assertEqual(report["complete_paired_triplets"], 2)
            self.assertFalse(report["all_288_complete"])
            self.assertEqual(report["compacted_summary"]["accepted_summary_compactions"], 2)
            self.assertEqual(report["compacted_summary"]["grade_difference"]["append262k"]["summary_win"], 1)
            self.assertEqual(report["never_compacted_summary"]["grade_difference"]["append262k"]["summary_loss"], 1)
            self.assertEqual(report["never_compacted_summary"]["grade_difference"]["recent32k"]["tie"], 1)
            self.assertEqual(report["compacted_summary"]["descriptive_totals_by_arm"]["summary32k"]["summary_input_tokens"], 100)
            self.assertEqual([row["task_number"] for row in report["paired_task_seeds"]], [1, 2])
            self.assertIn("no efficacy claim", report["interpretation"])


if __name__ == "__main__":
    unittest.main()
