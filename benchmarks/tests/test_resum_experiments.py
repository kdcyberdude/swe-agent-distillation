"""Scheduler invariants that can be checked without claiming a GPU result."""

import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from resum_experiments import (ARM_NAMES, GROUP_NAMES, is_infrastructure_failure,
                               load_plan, ordered_jobs, wait_gpu_release)
import resum_experiments as experiments
from resum_progress import episode_summary


class SchedulerTests(unittest.TestCase):
    def test_extension_requires_hash_bound_native32k_independent_assessments(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(experiments, "RESULTS", Path(temporary)):
            smoke = load_plan()
            directory = experiments.experiment_dir(smoke)
            directory.mkdir()
            (directory / "manifest.json").write_text("{}")
            (directory / "report.json").write_text("{}")
            for job in ordered_jobs(smoke):
                result = experiments.run_dir(smoke, job) / "result.json"
                result.parent.mkdir(parents=True, exist_ok=True)
                result.write_text('{"status":"complete"}')
            gate = {"decision": "approve_48_task_extension",
                    "smoke_manifest_sha256": experiments.digest(directory / "manifest.json"),
                    "smoke_report_sha256": experiments.digest(directory / "report.json"),
                    "assessment": "Reviewed smoke and both native-32k results."}
            for label, experiment_id in (("v1", "resum-native32k-graded-quality-v1"),
                                         ("v2", "resum-native32k-graded-quality-v2-httpx")):
                native = experiments.RESULTS / experiment_id
                native.mkdir()
                for name, contents in (("manifest.json", {"experiment_id": experiment_id}),
                                       ("report.json", {"experiment_id": experiment_id,
                                                        "integrity_valid": label == "v2"})):
                    (native / name).write_text(json.dumps(contents))
                (native / "independent_assessment.md").write_text("Independent review of grade and summaries.")
                for suffix, name in (("manifest", "manifest.json"), ("report", "report.json"),
                                     ("assessment", "independent_assessment.md")):
                    gate[f"native32k_{label}_{suffix}_sha256"] = experiments.digest(native / name)
            (directory / "extension_gate.json").write_text(json.dumps(gate))
            self.assertEqual(experiments.assessed_extension_plan(smoke)["experiment_id"], "resum-48-v1")
            assessment = experiments.RESULTS / "resum-native32k-graded-quality-v2-httpx/independent_assessment.md"
            assessment.write_text("Changed after approval.")
            with self.assertRaisesRegex(RuntimeError, "native-32k v2 artifact is missing or stale"):
                experiments.assessed_extension_plan(smoke)
            assessment.write_text(" ")
            gate["native32k_v2_assessment_sha256"] = experiments.digest(assessment)
            (directory / "extension_gate.json").write_text(json.dumps(gate))
            with self.assertRaisesRegex(RuntimeError, "native-32k v2 artifact is missing or stale"):
                experiments.assessed_extension_plan(smoke)

    def test_smoke_assignments_balance_each_arm_and_gpu_group(self):
        plan = load_plan()
        jobs = ordered_jobs(plan)
        self.assertEqual(len(jobs), 24)
        self.assertEqual(len({job["id"] for job in jobs}), 24)
        self.assertEqual(Counter((job["arm"], job["group"]) for job in jobs),
                         Counter({(arm, group): 4 for arm in ARM_NAMES for group in GROUP_NAMES}))
        for task in plan["tasks"]:
            self.assertEqual({job["arm"] for job in jobs if job["task"] == task}, set(ARM_NAMES))

    def test_reserved_generation_budget_includes_summary_requests(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with (directory / "context_requests.jsonl").open("w") as stream:
                stream.write(json.dumps({"kind": "agent", "input_tokens": 24000,
                                         "max_tokens": 8192}) + "\n")
                stream.write(json.dumps({"kind": "summary", "input_tokens": 31000,
                                         "max_tokens": 2048}) + "\n")
            metrics = episode_summary({"status": "complete", "context_management":
                                       {"summary_count": 1}}, directory, 32768)
            self.assertEqual(metrics["summary_count"], 1)
            self.assertEqual(metrics["checked_context_requests"], 2)
            self.assertEqual(metrics["max_reserved_context_tokens"], 33048)
            self.assertTrue(metrics["context_violation"])

    def test_gpu_release_wait_is_bounded_and_does_not_kill_processes(self):
        busy = [{"gpu": 0, "pid": 123}]
        with patch("resum_experiments.gpu_processes", side_effect=[busy, busy, []]) as probe, \
             patch("resum_experiments.time.sleep") as sleep:
            wait_gpu_release([0, 1, 5], timeout_seconds=5)
        self.assertEqual(probe.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        with patch("resum_experiments.gpu_processes", return_value=busy), \
             patch("resum_experiments.time.monotonic", side_effect=[0, 5]), \
             patch("resum_experiments.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "did not release"):
                wait_gpu_release([0, 1, 5], timeout_seconds=5)

    def test_retry_classification_does_not_retry_scored_failure(self):
        self.assertFalse(is_infrastructure_failure(
            {"status": "complete", "verification": {"resolved": False}}, 0))
        self.assertFalse(is_infrastructure_failure(
            {"status": "error", "error_type": "ValueError", "error": "bad tool call"}, 1))
        self.assertTrue(is_infrastructure_failure(
            {"status": "error", "error_type": "APIConnectionError"}, 1))
        self.assertTrue(is_infrastructure_failure({}, 1))


if __name__ == "__main__":
    unittest.main()
