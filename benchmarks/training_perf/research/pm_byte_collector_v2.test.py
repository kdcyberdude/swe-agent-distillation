"""CPU-only pilot controller checks; no GPU sensing, context or work."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pm_pilot", HERE / "pm_byte_collector_v2.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)

class ControllerTests(unittest.TestCase):
    def test_cpu_budget_checks_affinity_and_reports_time(self):
        self.assertGreaterEqual(pilot.cpu_usage(os.getpid(), set(os.sched_getaffinity(0))), 0)
        with self.assertRaisesRegex(RuntimeError, "escaped"):
            pilot.cpu_usage(os.getpid(), set())

    def test_stable_graphics_baseline_and_unexpected_compute_are_separate(self):
        telemetry = {"active_lab_jobs": [], "gpus": {2: {"utilization": 0, "owners": [{"pid": 5531, "type": "G"}]}}}
        self.assertEqual(pilot.graphics_baseline(telemetry, 2), {5531})
        pilot.check_current_owners({"owners": [{"pid": 5531, "type": "G"}, {"pid": 99, "type": "C"}]}, {5531}, 99, 100)
        telemetry["gpus"][2]["owners"].append({"pid": 77, "type": "C"})
        with self.assertRaisesRegex(RuntimeError, "selected compute owner"):
            pilot.graphics_baseline(telemetry, 2)
        telemetry["gpus"][2]["owners"].pop()
        telemetry["gpus"][2]["utilization"] = 6
        with self.assertRaises(RuntimeError):
            pilot.graphics_baseline(telemetry, 2)
        with self.assertRaisesRegex(RuntimeError, "Unexpected new"):
            pilot.check_current_owners({"owners": [{"pid": 78, "type": "G"}]}, {5531}, 99, 100)
        with self.assertRaisesRegex(RuntimeError, "unexpected compute"):
            pilot.check_current_owners({"owners": [{"pid": 5531, "type": "C+G"}]}, {5531}, 99, 100)

    def test_inherited_real_fds_keep_uuid_and_lab_reserved(self):
        with tempfile.TemporaryDirectory(dir=pilot.BUILD) as directory:
            lab = Path(directory)
            (lab / "gpu-leases").mkdir()
            with pilot.reservation(lab, [2]) as fds:
                code = """import fcntl,json,os,sys
fds=[int(x) for x in sys.argv[1:]]
paths=[os.readlink('/proc/self/fd/'+str(fd)) for fd in fds]
for path in paths:
 with open(path) as handle:
  try: fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError: pass
  else: raise AssertionError('inherited lease was released')
print(json.dumps(paths),flush=True)
sys.stdin.readline()
"""
                process = subprocess.Popen([sys.executable, "-c", code, *(str(fd) for fd in fds)], pass_fds=fds,
                                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                paths = json.loads(process.stdout.readline())
                self.assertEqual(paths, [str(lab / "lease.lock"), str(lab / "gpu-leases" / (pilot.UUIDS[2] + ".lock"))])
            # Parent released its context, but the worker still holds the same OFD.
            for path in paths:
                with open(path) as file:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            process.stdin.write("finish\n")
            process.stdin.flush()
            process.wait(timeout=3)
            process.stdin.close()
            process.stdout.close()
            self.assertEqual(process.returncode, 0)
            for path in paths:
                with open(path) as file:
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_process_group_timeout_terminates_bounded_child(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
        pilot.stop(process)
        self.assertIsNotNone(process.poll())

    def test_source_mismatch_rejected_before_gpu_sensing(self):
        with patch.object(pilot, "sha", return_value="mismatch"), patch.object(pilot, "sample") as sense:
            with patch.object(sys, "argv", ["pilot", "--gpu", "2"]):
                with self.assertRaisesRegex(RuntimeError, "Sealed source/library evidence changed"):
                    pilot.main()
            sense.assert_not_called()

    def test_cpu_plan_and_gpu6_exclusion(self):
        result = subprocess.run([sys.executable, str(HERE / "pm_byte_collector_v2.py"), "--gpu", "2"], capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["gpu_calls"], 0)
        bad = subprocess.run([sys.executable, str(HERE / "pm_byte_collector_v2.py"), "--gpu", "6"], capture_output=True, text=True, timeout=15)
        self.assertNotEqual(bad.returncode, 0)

if __name__ == "__main__":
    unittest.main()
