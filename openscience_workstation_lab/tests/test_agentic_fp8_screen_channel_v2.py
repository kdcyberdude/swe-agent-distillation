"""CPU-only recovery and admission tests for first24 FP8 screen."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import agentic_fp8_screen_channel_v2 as screen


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
            "AGENTICFP8SCREENCHV201"))
        self.patch_paths.start()
        self.addCleanup(self.patch_paths.stop)

    def result(self, resolved=False):
        baseline = json.loads((screen.ROOT /
            "benchmarks/results/agentic-27b/mini-swe-agent/rich_3471/result.json").read_text())
        value = {"status": "complete", "instance_id": self.task_id,
                 "model": "agentic-27b", "served_model_alias": screen.task4.MODEL,
                 "model_revision": screen.MODEL_REVISION,
                 "harness": "mini-swe-agent", "context_window": 262144,
                 "harness_version": screen.HARNESS_VERSION,
                 **{field: baseline[field] for field in
                    ("repo", "base_commit", "snapshot_head", "runner_revision")},
                 "grader_version": screen.GRADER_VERSION,
                 "grader_image_id": screen.GRADER_IMAGE,
                 "max_steps": None, "max_output_tokens_per_call": 65536,
                 "sampling": {"temperature": None, "top_p": None, "seed": None},
                 "tool_timeout_seconds": None,
                 "model_calls": 1, "elapsed_seconds": 10.0,
                 "verification": {"resolved": resolved, "pytest_exit_code": 1}}
        (self.episode / "result.json").write_text(json.dumps(value))
        return value

    def receipt(self, result, **changes):
        value = {"manifest_sha256": screen.sha(self.manifest),
                 "status": "task_and_verifier_complete", "runner_exit_code": 0,
                 "cleanup_state": "owned_containers_removed",
                 "remaining_owned_container_ids": [],
                 "task_result": {field: result.get(field) for field in screen.RECEIPT_FIELDS}}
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

    def test_wrong_or_missing_harness_and_context_rejected(self):
        for field, wrong in (("harness", "different-harness"),
                             ("context_window", 1),
                             ("runner_revision", "wrong"),
                             ("base_commit", "wrong"),
                             ("snapshot_head", "wrong")):
            result = self.result(True)
            self.receipt(result)
            result[field] = wrong
            (self.episode / "result.json").write_text(json.dumps(result))
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "adjudication"):
                screen.verified_outcome(1)
            result.pop(field)
            (self.episode / "result.json").write_text(json.dumps(result))
            with self.subTest(field=field, missing=True), self.assertRaisesRegex(RuntimeError, "adjudication"):
                screen.verified_outcome(1)

    def test_direct_outcome_check_rejects_drifted_baseline(self):
        result = self.result(True)
        self.receipt(result)
        baseline = Path(self.temp.name) / "baseline.json"
        baseline.write_text("{}")
        row = {"instance_id": self.task_id, "result_path": "baseline.json",
               "result_sha256": "0" * 64}
        with patch.object(screen, "ROOT", Path(self.temp.name)), patch.object(
                screen, "cohort", return_value={"agentic_baseline_48": [row]}):
            with self.assertRaisesRegex(RuntimeError, "baseline drifted"):
                screen.verified_outcome(1)

    def test_shard_revision_and_completeness_preflight(self):
        model = Path(self.temp.name) / "model"
        metadata = model / ".cache/huggingface/download"
        metadata.mkdir(parents=True)
        (metadata / "config.json.metadata").write_text(screen.MODEL_REVISION + "\n")
        names = [f"model-{i:05d}-of-00012.safetensors" for i in range(1, 13)]
        (model / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {f"tensor-{i}": name for i, name in enumerate(names)}}))
        for name in names:
            (model / name).write_bytes(b"fixture")
            (metadata / f"{name}.metadata").write_text(screen.MODEL_REVISION + "\n")
        screen.validate_model_shards(model)
        (metadata / f"{names[0]}.metadata").write_text("WRONG_REVISION\n")
        with self.assertRaisesRegex(RuntimeError, "shard revision"):
            screen.validate_model_shards(model)
        (metadata / f"{names[0]}.metadata").write_text(screen.MODEL_REVISION + "\n")
        (model / names[0]).unlink()
        with self.assertRaisesRegex(RuntimeError, "shards missing"):
            screen.validate_model_shards(model)

    def test_runtime_disk_floor_stops_owned_server(self):
        stop = threading.Event()
        faults = []
        process = SimpleNamespace(pid=12345, poll=lambda: None)
        def inherited(_process, event, _faults, *_args):
            event.wait(3)
        with patch.object(screen, "ORIGINAL_RESOURCE_MONITOR", side_effect=inherited), patch.object(
                screen.shutil, "disk_usage", return_value=SimpleNamespace(free=99 * 1024**3)), patch.object(
                screen.os, "killpg") as killed:
            screen.monitor_with_disk(process, stop, faults, self.artifact / "telemetry.jsonl",
                                     self.artifact / "server.log", self.artifact / "swap", 0.0)
        self.assertTrue(stop.is_set())
        self.assertIn("100 GiB disk free-space floor breached", faults[0])
        killed.assert_called_once_with(12345, screen.signal.SIGTERM)

    def test_unexpected_inherited_monitor_exit_stops_server(self):
        stop = threading.Event()
        faults = []
        process = SimpleNamespace(pid=12345, poll=lambda: None)
        with patch.object(screen, "ORIGINAL_RESOURCE_MONITOR", return_value=None), patch.object(
                screen.os, "killpg") as killed:
            screen.monitor_with_disk(process, stop, faults, self.artifact / "telemetry.jsonl",
                                     self.artifact / "server.log", self.artifact / "swap", 0.0)
        self.assertTrue(stop.is_set())
        self.assertIn("exited without a stop request", faults[0])
        killed.assert_called_once_with(12345, screen.signal.SIGTERM)

    def test_lease_identity_and_unit_main_pid_required(self):
        state = Path(self.temp.name) / "state.json"
        state.write_text(json.dumps({"active_lab_jobs": [{
            "id": "AGENTICFP8SCREENCHV201",
            "unit": "grpo-lab-agenticfp8screenchv201.service",
            "gpu_uuids": screen.GPU_UUIDS, "ports": [8036], "docker_slots": 1}]}))
        with patch.object(screen.task4.previous.prior.base, "STATE", state), patch.object(
                screen.subprocess, "run", return_value=SimpleNamespace(stdout="1\n")):
            with self.assertRaisesRegex(RuntimeError, "main process"):
                screen.owned_lease("AGENTICFP8SCREENCHV201",
                                   "grpo-lab-agenticfp8screenchv201.service")
        state.write_text(json.dumps({"active_lab_jobs": []}))
        with patch.object(screen.task4.previous.prior.base, "STATE", state):
            with self.assertRaisesRegex(RuntimeError, "lease not active"):
                screen.owned_lease("AGENTICFP8SCREENCHV201",
                                   "grpo-lab-agenticfp8screenchv201.service")

    def test_execute_refuses_unreviewed_candidate_before_side_effect(self):
        with patch.object(screen, "manifest", return_value={
                "admission": "candidate_pending_independent_review",
                "independent_review": None}):
            with self.assertRaisesRegex(RuntimeError, "Independent review"):
                screen.run(1)


if __name__ == "__main__":
    unittest.main()
