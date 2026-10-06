import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "openscience_workstation_lab/orchestration"))
import secondary_cohort_queue_v1 as queue


class SecondaryQueueTests(unittest.TestCase):
    def test_reused_unit_rejected_before_actor_or_lease_operations(self):
        owner = {"unit": "old.service", "invocation_id": "a" * 32, "main_pid": 123,
                 "main_start_ticks": 10, "control_group": "/old.service"}
        class Ops:
            def show(self, unit):
                return {"ActiveState": "inactive", "InvocationID": "b" * 32, "MainPID": "0"}
        with patch.object(queue.parent, "Ops", Ops), patch.object(queue.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "terminal proof"):
                queue.terminal({}, owner)
        run.assert_not_called()

    def test_unresolved_original_actor_cleanup_stops_before_lease_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory)
            (artifact / "receipt.json").write_text(json.dumps({"owned_container_ids": ["a" * 64],
                "remaining_owned_container_ids": ["a" * 64], "cleanup_state": "unresolved"}))
            with patch.object(queue.parent, "terminal_owned"), patch.object(queue.subprocess, "run") as run:
                with self.assertRaisesRegex(RuntimeError, "cleanup"):
                    queue.terminal({"resource_request": {"artifact_root": str(artifact)}}, {})
            run.assert_not_called()

    def test_original_actor_still_exists_prevents_next_task(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory)
            (artifact / "receipt.json").write_text(json.dumps({"owned_container_ids": ["a" * 64],
                "remaining_owned_container_ids": [], "cleanup_state": "owned_containers_removed", "monitor_faults": []}))
            with patch.object(queue.parent, "terminal_owned"), patch.object(queue.subprocess, "run",
                    return_value=subprocess.CompletedProcess([], 0, "[]", "")):
                with self.assertRaisesRegex(RuntimeError, "confirmed absent"):
                    queue.terminal({"resource_request": {"artifact_root": str(artifact)}}, {})

    def test_duplicate_attempt_record_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "attempt.json"
            queue.write(path, {"attempt": 1})
            with self.assertRaises(FileExistsError):
                queue.write(path, {"attempt": 2})
            self.assertEqual(json.loads(path.read_text()), {"attempt": 1})


if __name__ == "__main__":
    unittest.main()
