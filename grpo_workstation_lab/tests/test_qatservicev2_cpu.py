"""CPU-only fault checks for the persistent QAT service candidate."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
import qatservicev2_attest as attestor  # noqa: E402
import qatservicev2_launcher as launcher  # noqa: E402
import qatservicev2_promote as promote  # noqa: E402
import vllm30_v2_natural14_resident_launcher_v1 as natural14  # noqa: E402


def snapshot():
    members = {100, 200, 201, 202}
    properties = {"ActiveState": "active", "ControlGroup": attestor.CGROUP,
                  "InvocationID": "a" * 32, "MainPID": "100"}
    compute = {200 + rank: uuid for rank, uuid in enumerate(attestor.witness.UUIDS)}
    processes = {pid: {"pid": pid, "start_ticks": pid} for pid in members}
    return properties, members, compute, processes, {100}


class ServiceTests(unittest.TestCase):
    def test_exact_natural14_serving_argv_and_bounded_manifest(self):
        manifest = json.loads((launcher.ARTIFACT / "manifest.json").read_text())
        self.assertEqual(launcher.argv(), natural14.argv())
        self.assertEqual(manifest["resource_request"]["timeout_seconds"], 7200)
        self.assertEqual(manifest["resource_request"]["gpu_uuids"],
                         list(attestor.witness.UUIDS))
        self.assertEqual(manifest["resource_request"]["ports"], [8023])
        self.assertIn("--no-async-scheduling", launcher.argv())
        self.assertNotIn("GRPO_LAB_CAPTURE_DIR", launcher.launch_env({"INVOCATION_ID": "a" * 32}))
        self.assertEqual(launcher.launch_env({"INVOCATION_ID": "a" * 32})
                         ["GRPO_LAB_V2_RESIDENT_ENABLE"], "1")

    def test_wrong_frontend_pid_fails_before_witness(self):
        properties, members, compute, processes, listeners = snapshot()
        properties["MainPID"] = "999"
        with patch.object(attestor.witness, "attest_pre") as witness, self.assertRaisesRegex(
                RuntimeError, "PID, cgroup"):
            attestor.attest_snapshot((properties, members, compute, processes, listeners), {})
        witness.assert_not_called()

    def test_missing_or_foreign_gpu_worker_fails_before_witness(self):
        properties, members, compute, processes, listeners = snapshot()
        compute[202] = "GPU-foreign"
        with patch.object(attestor.witness, "attest_pre") as witness, self.assertRaisesRegex(
                RuntimeError, "GPU worker"):
            attestor.attest_snapshot((properties, members, compute, processes, listeners), {})
        witness.assert_not_called()

    def test_wrong_checkpoint_slice_fails_before_attestation_output(self):
        fake = {"invocation_id": "a" * 32,
                "workers": [{"pp_rank": 0, "pid": 200, "resident_sha256": "digest"}]}
        properties, members, compute, processes, listeners = snapshot()
        scope = {"event": "evaluation_capture_suppressed_after_activation",
                 "pid": 100, "invocation_id": "a" * 32,
                 "activation_capture_dir": str(attestor.OUT / "capture"),
                 "strict_capture_env_absent": True}
        scope_worker = dict(scope, pid=200)
        clean_env = [f"GRPO_LAB_QATSERVICEV2_ACTIVATION_CAPTURE_DIR={attestor.OUT / 'capture'}".encode(),
                     f"PYTHONPATH={launcher.SITE}:{launcher.ADAPTERS}".encode()]
        with patch.object(attestor.witness, "attest_pre", return_value=fake), patch.object(
                attestor.witness, "_json", side_effect=[(scope, "scope"),
                                                       (scope_worker, "scope"),
                                                       ({"checkpoint": "wrong"}, "digest")]), patch.object(
                attestor, "process_env", return_value=clean_env), patch.object(
                attestor.witness, "_expected_selected", return_value=({"path": "model"}, [])), self.assertRaisesRegex(
                RuntimeError, "selected resident/source"):
            attestor.attest_snapshot((properties, members, compute, processes, listeners),
                                     {"installed": {}})

    def test_service_turnover_between_live_snapshots_rejected(self):
        first = snapshot()
        second = snapshot()
        second[0]["InvocationID"] = "b" * 32
        with patch.object(promote, "ready_files", return_value=True), patch.object(
                promote.witness, "live_snapshot", side_effect=[first, second]), patch.object(
                promote, "attest_snapshot", return_value={"status": "live_selected_resident_identity_pass"}), self.assertRaisesRegex(
                RuntimeError, "changed during"):
            promote.one_attempt({})


if __name__ == "__main__":
    unittest.main()
