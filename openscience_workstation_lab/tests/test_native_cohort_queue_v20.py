import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "openscience_workstation_lab/orchestration"))
sys.path.insert(0, str(ROOT / "openscience_workstation_lab/adapters"))
import native_cohort_queue_v20 as queue
import run_one_openscience_v20 as runner


class QueueControlsTests(unittest.TestCase):
    def test_ready_primary_stops_admission_before_any_process_operation(self):
        with patch.object(Path, "read_text", return_value=json.dumps({"six_gpu_drain": {"current_ready": True}})), \
                patch.object(queue.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "reserved all six"):
                queue.before_task({}, {})
        run.assert_not_called()

    def test_reused_original_unit_is_rejected_before_actor_or_lease_operations(self):
        owner = {"unit": "old.service", "invocation_id": "a" * 32, "main_pid": 123,
                 "main_start_ticks": 10, "control_group": "/old.service"}
        class Ops:
            def show(self, unit):
                return {"ActiveState": "inactive", "InvocationID": "b" * 32,
                        "MainPID": "0", "ControlGroup": ""}
        with patch.object(queue.parent, "Ops", Ops), patch.object(queue.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "terminal proof"):
                queue.terminal_task({}, owner)
        run.assert_not_called()

    def test_missing_original_actor_receipt_stops_before_lease_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "result.json").write_text(json.dumps({"status": "error", "cleanup": {}}))
            with patch.object(queue.parent, "terminal_owned"), patch.object(queue.subprocess, "run") as run:
                with self.assertRaisesRegex(RuntimeError, "actor cleanup"):
                    queue.terminal_task({"command": ["--output-dir", str(out)]}, {})
            run.assert_not_called()

    def test_existing_original_actor_stops_before_lease_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "result.json").write_text(json.dumps({"status": "complete", "actor_container_id": "a" * 64,
                "actor_returned_id": "a" * 64, "cleanup": {"actor_removed": True,
                    "host_relay_stopped": True, "telemetry_stopped": True}}))
            with patch.object(queue.parent, "terminal_owned"), \
                    patch.object(queue.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "[]", "")):
                with self.assertRaisesRegex(RuntimeError, "confirmed absent"):
                    queue.terminal_task({"command": ["--output-dir", str(out)]}, {})

    def test_attempt_receipt_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "attempt.json"
            queue.write(path, {"attempt": 1})
            with self.assertRaises(FileExistsError):
                queue.write(path, {"attempt": 2})
            self.assertEqual(json.loads(path.read_text()), {"attempt": 1})

    def test_actual_generic_entry_rejects_invalid_or_mismatched_task_before_live_gate(self):
        manifest = ROOT / "openscience_workstation_lab/experiments/OPENSCIENCECOHORTV20QATV91TASK19_LEASE/manifest.json"
        command = json.loads(manifest.read_text())["command"]
        start = command.index(str(ROOT / "openscience_workstation_lab/adapters/run_one_openscience_v20.py"))
        for number in (0, 25, 5):
            args = command[start:]
            args[args.index("--canonical-task-number") + 1] = str(number)
            with self.subTest(number=number), patch.object(sys, "argv", args), \
                    patch.object(runner.live, "await_initial_attestation") as attest, \
                    patch.object(runner, "run") as execute:
                with self.assertRaises(SystemExit):
                    runner.main()
                attest.assert_not_called()
                execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
