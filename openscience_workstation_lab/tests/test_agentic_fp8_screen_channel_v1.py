"""CPU-only recovery and admission tests for first24 FP8 screen."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import agentic_fp8_screen_channel_v1 as screen


class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.manifest = base / "manifest.json"
        self.manifest.write_text("{}\n")
        self.artifact = base / "attempt"
        self.episode = self.artifact / "episode"
        self.episode.mkdir(parents=True)
        self.task_id = "rich_3471"
        self.patch_paths = patch.object(screen, "paths", return_value=(
            self.task_id, self.manifest, self.artifact, self.episode,
            "AGENTICFP8SCREENCH01"))
        self.patch_paths.start()
        self.addCleanup(self.patch_paths.stop)

    def result(self, resolved=False):
        value = {"status": "complete", "instance_id": self.task_id,
                 "model": "agentic-27b", "served_model_alias": screen.task4.MODEL,
                 "model_revision": screen.MODEL_REVISION,
                 "harness_version": screen.HARNESS_VERSION,
                 "grader_version": screen.GRADER_VERSION,
                 "grader_image_id": screen.GRADER_IMAGE,
                 "max_steps": None, "max_output_tokens_per_call": 65536,
                 "sampling": {"temperature": None, "top_p": None, "seed": None},
                 "tool_timeout_seconds": None,
                 "verification": {"resolved": resolved, "pytest_exit_code": 1}}
        (self.episode / "result.json").write_text(json.dumps(value))
        return value

    def receipt(self, result, **changes):
        value = {"manifest_sha256": screen.sha(self.manifest),
                 "status": "task_and_verifier_complete", "runner_exit_code": 0,
                 "cleanup_state": "owned_containers_removed",
                 "remaining_owned_container_ids": [],
                 "task_result": {"verification": result["verification"]}}
        value.update(changes)
        (self.artifact / "receipt.json").write_text(json.dumps(value))

    def test_completed_verifier_failure_is_retained(self):
        result = self.result(False)
        self.receipt(result)
        self.assertEqual(screen.verified_outcome(1)["resolved"], False)

    def test_timeout_or_partial_receipt_is_not_skipped(self):
        result = self.result(False)
        self.receipt(result, status="failed", error="TimeoutError")
        with self.assertRaisesRegex(RuntimeError, "adjudication"):
            screen.verified_outcome(1)

    def test_missing_verifier_result_is_not_skipped(self):
        (self.artifact / "receipt.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "without verifier"):
            screen.verified_outcome(1)

    def test_manifest_change_invalidates_completed_receipt(self):
        result = self.result(True)
        self.receipt(result)
        self.manifest.write_text('{"changed":true}\n')
        with self.assertRaisesRegex(RuntimeError, "adjudication"):
            screen.verified_outcome(1)

    def test_lease_identity_and_unit_main_pid_required(self):
        state = Path(self.temp.name) / "state.json"
        state.write_text(json.dumps({"active_lab_jobs": [{
            "id": "AGENTICFP8SCREENCH01",
            "unit": "grpo-lab-agenticfp8screench01.service",
            "gpu_uuids": screen.GPU_UUIDS, "ports": [8036], "docker_slots": 1}]}))
        with patch.object(screen.task4.previous.prior.base, "STATE", state), patch.object(
                screen.subprocess, "run", return_value=SimpleNamespace(stdout="1\n")):
            with self.assertRaisesRegex(RuntimeError, "main process"):
                screen.owned_lease("AGENTICFP8SCREENCH01",
                                   "grpo-lab-agenticfp8screench01.service")
        state.write_text(json.dumps({"active_lab_jobs": []}))
        with patch.object(screen.task4.previous.prior.base, "STATE", state):
            with self.assertRaisesRegex(RuntimeError, "lease not active"):
                screen.owned_lease("AGENTICFP8SCREENCH01",
                                   "grpo-lab-agenticfp8screench01.service")

    def test_execute_refuses_unreviewed_candidate_before_side_effect(self):
        with patch.object(screen, "manifest", return_value={
                "admission": "candidate_pending_independent_review",
                "independent_review": None}):
            with self.assertRaisesRegex(RuntimeError, "Independent review"):
                screen.run(1)


if __name__ == "__main__":
    unittest.main()
