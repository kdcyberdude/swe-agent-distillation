import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "orchestration"))
import lease_run_parallel_v1 as launcher


class ParallelAdmissionTests(unittest.TestCase):
    def exercise(self, existing=None, request=None, *, cpu_count=48, disk_gib=500):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            req = dict(gpu_uuids=["GPU-new"], ports=[8001], physical_gpu_indices=[],
                       per_gpu_peak_vram_gib_estimate=1, per_gpu_reserve_gib=0,
                       cpu_threads=8, host_ram_peak_gib_estimate=16,
                       host_ram_reserve_gib=8, docker_slots=1, disk_free_min_gib=100,
                       disk_output_quota_gib=2, timeout_seconds=3600,
                       artifact_root=str(root / "artifact"))
            req.update(request or {})
            other = dict(id="OTHER", unit="other.service", gpu_uuids=["GPU-other"],
                         ports=[8002], cpu_threads=8, host_ram_peak_gib_estimate=64,
                         host_ram_reserve_gib=32, docker_slots=1)
            other.update(existing or {})
            state = root / "state.json"
            state.write_text(json.dumps(dict(leases=[other], active_lab_jobs=[other])))
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(dict(id="NEW", resource_request=req,
                                               command=["/usr/bin/python3", "entry.py"])))
            launched = {"value": False}

            def unit_state(unit):
                if unit == "other.service":
                    return "active", "123"
                return ("active", "456") if launched["value"] else ("inactive", "0")

            def systemd_run(*_args, **_kwargs):
                launched["value"] = True
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(launcher, "STATE", state), patch.object(
                    launcher, "LOCK", root / "lease.lock"), patch.object(
                    launcher, "unit_state", side_effect=unit_state), patch.object(
                    launcher, "call", return_value=""), patch.object(
                    launcher, "snapshot_code", return_value={}), patch.object(
                    launcher.subprocess, "run", side_effect=systemd_run) as run, patch.object(
                    launcher.shutil, "disk_usage", return_value=SimpleNamespace(
                        free=disk_gib * 1024**3)), patch.object(
                    launcher.os, "cpu_count", return_value=cpu_count):
                try:
                    launcher.launch(manifest)
                except RuntimeError:
                    run.assert_not_called()
                    self.assertEqual(len(json.loads(state.read_text())["leases"]), 1)
                    raise
            row = json.loads(state.read_text())
            return row, run.call_args[0][0]

    def test_two_disjoint_tasks_commit_original_pid_and_bounded_unit(self):
        row, argv = self.exercise()
        self.assertEqual(sum(x["docker_slots"] for x in row["leases"]), 2)
        self.assertEqual(row["active_lab_jobs"][-1]["main_pid_at_launch"], "456")
        for item in ("--property=MemoryMax=25769803776", "--property=MemorySwapMax=0",
                     "--property=CPUQuota=800%", "--property=Restart=no"):
            self.assertIn(item, argv)

    def test_third_docker_slot_is_rejected_before_launch(self):
        with self.assertRaisesRegex(RuntimeError, "capped at two"):
            self.exercise(existing={"docker_slots": 2})

    def test_gpu_and_port_overlap_are_still_rejected(self):
        for mutation in ({"gpu_uuids": ["GPU-other"]}, {"ports": [8002]}):
            with self.subTest(mutation=mutation), self.assertRaisesRegex(RuntimeError, "Conflicting"):
                self.exercise(request=mutation)

    def test_cpu_ram_and_disk_limits_are_still_rejected(self):
        for kwargs, message in (({"cpu_count": 12}, "CPU thread"),
                                ({"existing": {"host_ram_peak_gib_estimate": 220}}, "Host RAM"),
                                ({"disk_gib": 101}, "disk headroom")):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(RuntimeError, message):
                self.exercise(**kwargs)


if __name__ == "__main__":
    unittest.main()
