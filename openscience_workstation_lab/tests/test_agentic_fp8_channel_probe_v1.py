"""CPU contract checks; never starts vLLM or queries GPUs."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "openscience_workstation_lab/adapters/agentic_fp8_channel_probe_v1.py"
spec = importlib.util.spec_from_file_location("agentic_fp8_channel_probe_v1", SCRIPT)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class ProbeContractTest(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(probe.MANIFEST.read_text())

    def test_frozen_contract_and_no_gpu6(self):
        probe.validate(self.manifest)
        self.assertEqual(self.manifest["resource_request"]["physical_gpu_indices"], [2, 3, 4])
        self.assertEqual(self.manifest["resource_request"]["ports"], [8030])
        self.assertNotIn("6", probe.SERVER_ARGS)
        self.assertEqual(probe.REQUEST["temperature"], 0)
        self.assertEqual(probe.REQUEST["top_p"], 1)
        self.assertEqual(probe.REQUEST["max_tokens"], 16)
        self.assertEqual(self.manifest["admission"], "blocked_unmeasured_4090_fp8_peak")

    def test_dry_run_shows_exact_shared_lease_command(self):
        output = subprocess.check_output([sys.executable, str(SCRIPT), "--dry-run"], text=True)
        result = json.loads(output)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["unit"], "grpo-lab-agenticfp8channel0.service")
        self.assertEqual(result["lease_command"], [
            sys.executable, str(ROOT / "grpo_workstation_lab/orchestration/lease_run.py"),
            str(probe.MANIFEST)])
        lease_source = (ROOT / "grpo_workstation_lab/orchestration/lease_run.py").read_text()
        self.assertIn('"--property=MemorySwapMax=0"', lease_source)
        self.assertIn('f"--property=RuntimeMaxSec={req[\'timeout_seconds\']}"', lease_source)

    def test_source_drift_fails_closed(self):
        with patch.dict(probe.PINNED, {"models/agentic-27b/config.json": "0" * 64}):
            with self.assertRaisesRegex(RuntimeError, "Source drift"):
                probe.validate(self.manifest)

    def test_manifest_drift_fails_closed(self):
        self.manifest["resource_request"]["ports"] = [8000]
        with self.assertRaisesRegex(RuntimeError, "Manifest contract drift"):
            probe.validate(self.manifest)

    def test_blocked_execution_never_starts_process(self):
        with patch.object(probe.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "4090 launch blocked"):
                probe.execute(self.manifest)
            popen.assert_not_called()

    def test_shared_lease_conflict_fails_closed(self):
        state = {"active_lab_jobs": [
            {"id": "AGENTICFP8CHANNEL0", "unit": probe.UNIT,
             "gpu_uuids": probe.GPU_UUIDS, "ports": [8030]},
            {"id": "OTHER", "unit": "grpo-lab-other.service",
             "gpu_uuids": [probe.GPU_UUIDS[0]], "ports": []}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text(json.dumps(state))
            with patch.object(probe, "STATE", path):
                with self.assertRaisesRegex(RuntimeError, "Shared lease conflict"):
                    probe.owned_lease()


if __name__ == "__main__":
    unittest.main()
