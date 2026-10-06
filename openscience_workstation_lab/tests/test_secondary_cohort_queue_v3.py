import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "openscience_workstation_lab/orchestration"))
import secondary_cohort_queue_v3 as queue


class SecondaryQueueTests(unittest.TestCase):
    def main_fixture(self, root):
        out = root / "out"
        out.mkdir()
        manifest = {"id": "TASK04", "command": ["python", "unchanged.py"], "source_sha256": {},
                    "resource_request": {"cpu_threads": 8},
                    "status": "candidate_pending_independent_review", "admission": "candidate_pending_independent_review",
                    "independent_review": None}
        candidate = root / "candidate.json"
        candidate.write_text(json.dumps(manifest))
        report = root / "report.json"
        report.write_text(json.dumps({"decision": "approved", "approval_marker": "APPROVED_AGENTICFP8COMP32KV1",
                                     "candidate_manifest_sha256": queue.parent.sha(candidate), "source_sha256": {}}))
        pointer = {"decision": "approved", "artifact_path": str(report), "artifact_sha256": queue.parent.sha(report)}
        manifest.update(status="approved_for_one_bounded_task", admission="approved_after_independent_review", independent_review=pointer)
        path = root / "manifest.json"
        path.write_text(json.dumps(manifest))
        predecessor = root / "predecessor.json"
        predecessor.write_text("{}")
        authorization = {"predecessor": {"manifest_path": "predecessor.json", "manifest_sha256": queue.parent.sha(predecessor), "owner": {}},
                         "individual_reviews": {"4": pointer}}
        row = {"canonical_task_number": 4, "manifest_path": "manifest.json", "candidate_manifest_path": "candidate.json",
               "candidate_manifest_sha256": queue.parent.sha(candidate), "individual_review_path": "report.json"}
        (out / "prospective_queue_v1.json").write_text(json.dumps({"remaining_tasks": [row]}))
        (root / "workstation_campaign").mkdir()
        (root / "workstation_campaign/parallel_plan_v1.json").write_text(json.dumps({"six_gpu_drain": {"current_ready": False}}))
        state = root / "state.json"
        state.write_text(json.dumps({"leases": []}))
        return out, path, state, authorization

    def test_actual_main_creates_exclusive_directory_and_receipt_before_first_lease_launch(self):
        class ReachedLaunch(Exception):
            pass
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out, path, state, auth = self.main_fixture(root)
            def run(command, **kwargs):
                if command[:2] == ["docker", "ps"]:
                    return subprocess.CompletedProcess(command, 0, "", "")
                self.assertEqual(command[0], "/usr/bin/python3")
                self.assertEqual(command[-1], str(path))
                receipt = out / "task_04/attempt.json"
                self.assertTrue(receipt.is_file())
                self.assertEqual(json.loads(receipt.read_text())["admitted_manifest_sha256"], queue.parent.sha(path))
                self.assertEqual(receipt.parent.stat().st_mode & 0o777, 0o700)
                raise ReachedLaunch
            with patch.object(queue, "ROOT", root), patch.object(queue, "OUT", out), \
                    patch.object(queue, "source_gate", return_value=auth), \
                    patch.object(queue, "wait_terminal", return_value={"terminal": True}), \
                    patch.object(queue.lease, "STATE", state), patch.object(queue.subprocess, "run", side_effect=run):
                with self.assertRaises(ReachedLaunch):
                    queue.main()

    def test_actual_main_rejects_changed_command_or_resources_before_dispatch(self):
        for field in ("command", "resource_request"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                out, path, state, auth = self.main_fixture(root)
                manifest = json.loads(path.read_text())
                manifest[field] = ["python", "foreign.py"] if field == "command" else {"cpu_threads": 48}
                path.write_text(json.dumps(manifest))
                with patch.object(queue, "ROOT", root), patch.object(queue, "OUT", out), \
                        patch.object(queue, "source_gate", return_value=auth), \
                        patch.object(queue, "wait_terminal", return_value={"terminal": True}), \
                        patch.object(queue.subprocess, "run") as run:
                    with self.assertRaisesRegex(RuntimeError, "immutable manifest"):
                        queue.main()
                run.assert_not_called()
                self.assertFalse((out / "task_04").exists())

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
