"""CPU checks for the separately reviewed 4090 load-probe candidate."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
ADAPTERS = ROOT / "openscience_workstation_lab/adapters"
sys.path.insert(0, str(ADAPTERS))
import agentic_fp8_channel_probe_v2 as probe  # noqa: E402


class CandidateTest(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(probe.MANIFEST.read_text())

    def test_contract_and_dry_run(self):
        probe.validate(self.manifest)
        output = json.loads(subprocess.check_output(
            [sys.executable, str(ADAPTERS / "agentic_fp8_channel_probe_v2.py"), "--dry-run"], text=True))
        self.assertEqual(output["unit"], "grpo-lab-agenticfp8channel1.service")
        self.assertEqual(output["admission"], self.manifest["admission"])
        self.assertEqual(output["lease_command"], [
            sys.executable, str(ROOT / "grpo_workstation_lab/orchestration/lease_run.py"),
            str(probe.MANIFEST)])
        self.assertEqual(self.manifest["resource_request"]["physical_gpu_indices"], [2, 3, 4])
        self.assertEqual(self.manifest["resource_request"]["ports"], [8031])
        self.assertEqual(self.manifest["resource_request"]["per_gpu_reserve_gib"], 2)
        self.assertEqual(self.manifest["resource_request"]["timeout_seconds"], 900)
        self.assertEqual(self.manifest["resource_request"]["per_gpu_peak_vram_gib_estimate"], 21)
        self.assertEqual(self.manifest["request"], probe.REQUEST)
        self.assertEqual(self.manifest["request"]["max_tokens"], 16)
        self.assertEqual(self.manifest["request"]["temperature"], 0)
        self.assertIs(self.manifest["request"]["return_token_ids"], True)
        self.assertNotIn("6", self.manifest["resource_request"]["physical_gpu_indices"])

    def test_review_gate_prevents_launch(self):
        unapproved = dict(self.manifest)
        unapproved["status"] = "candidate_pending_independent_review"
        unapproved["admission"] = "candidate_pending_independent_review"
        unapproved["independent_review"] = None
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "manifest.json"
            manifest_path.write_text(json.dumps(unapproved))
            with patch.object(probe, "MANIFEST", manifest_path), patch.object(
                    probe.subprocess, "Popen") as popen:
                with self.assertRaisesRegex(RuntimeError, "Independent review gate"):
                    probe.execute(unapproved)
                popen.assert_not_called()
                receipt = json.loads((Path(directory) / "probe_result.json").read_text())
                self.assertEqual(receipt["status"], "failed_before_or_during_launch")

    def test_local_source_snapshot_is_create_only(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "manifest.json"
            manifest_path.write_text(json.dumps(self.manifest))
            with patch.object(probe, "MANIFEST", manifest_path):
                receipt = probe.snapshot_sources()
                self.assertEqual(len(receipt), 3)
                self.assertEqual(probe.base.digest(Path(directory) / "source_snapshot_v2" /
                                                   "agentic_fp8_channel_probe_v1.py"),
                                 probe.PINNED_EXTRA["openscience_workstation_lab/adapters/agentic_fp8_channel_probe_v1.py"])
                with self.assertRaises(FileExistsError):
                    probe.snapshot_sources()

    def test_cleanup_failure_preserves_terminal_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "manifest.json"
            manifest_path.write_text(json.dumps(self.manifest))
            with patch.object(probe, "MANIFEST", manifest_path), patch.object(
                    probe, "_execute_inner") as inner:
                def fail_after_receipt(_):
                    probe.save_result({"status": "completed_short_probe", "cleanup_state": "stopping"}, create=True)
                    raise RuntimeError("cleanup failed")
                inner.side_effect = fail_after_receipt
                with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
                    probe.execute(self.manifest)
                receipt = json.loads((Path(directory) / "probe_result.json").read_text())
                self.assertEqual(receipt["status"], "failed")
                self.assertIn("cleanup failed", receipt["cleanup_error"])

    def test_source_and_manifest_drift_fail_closed(self):
        with patch.dict(probe.PINNED_EXTRA, {
                "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/online/fp8.py": "0" * 64}):
            with self.assertRaisesRegex(RuntimeError, "Source drift"):
                probe.validate(self.manifest)
        self.manifest["resource_request"]["ports"] = [8000]
        with self.assertRaisesRegex(RuntimeError, "Candidate manifest drift"):
            probe.validate(self.manifest)

    def test_all_resource_and_status_fields_are_pinned(self):
        fields = {"cpu_threads": 4, "host_ram_peak_gib_estimate": 32,
                  "host_ram_reserve_gib": 16, "disk_free_min_gib": 50,
                  "disk_output_quota_gib": 1}
        for field, value in fields.items():
            with self.subTest(field=field):
                changed = json.loads(probe.MANIFEST.read_text())
                changed["resource_request"][field] = value
                with self.assertRaisesRegex(RuntimeError, "Candidate manifest drift"):
                    probe.validate(changed)
        self.manifest["status"] = "unexpected_status"
        with self.assertRaisesRegex(RuntimeError, "Candidate manifest drift"):
            probe.validate(self.manifest)

    def test_live_reserve_abort(self):
        rows = [{"free_mib": "2047"}] * 3
        with patch.object(probe.base, "gpu_rows", return_value=rows), patch.object(
                probe.base, "worker_processes", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "reserve breached"):
                probe.sample(io.StringIO(), 1.0)

    def test_shared_lease_conflict(self):
        state = {"active_lab_jobs": [
            {"id": "AGENTICFP8CHANNEL1", "unit": probe.UNIT,
             "gpu_uuids": probe.base.GPU_UUIDS, "ports": [8031]},
            {"id": "OTHER", "unit": "other.service", "gpu_uuids": [], "ports": [8031]}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text(json.dumps(state))
            with patch.object(probe.base, "STATE", path):
                with self.assertRaisesRegex(RuntimeError, "Shared lease conflict"):
                    probe.owned_lease()


if __name__ == "__main__":
    unittest.main()
