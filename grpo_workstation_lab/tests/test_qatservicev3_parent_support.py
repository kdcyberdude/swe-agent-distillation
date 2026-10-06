"""CPU fault injection for version 3 parent support cleanup."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
import qatservicev3_parent_support as parent  # noqa: E402


class FakeOps:
    def __init__(self, unit: str, command: list[str], *, timeout_after_start: bool = False):
        self.unit = unit
        self.command = command
        self.timeout_after_start = timeout_after_start
        self.active = True
        self.invocation = "a" * 32
        self.pid = 1234
        self.stops = []

    def run(self, command, *, timeout):
        if command[:3] == ["systemctl", "--user", "stop"]:
            self.stops.append(command[3])
            self.active = False
            return subprocess.CompletedProcess(command, 0, "", "")
        if self.timeout_after_start:
            raise subprocess.TimeoutExpired(command, timeout)
        return subprocess.CompletedProcess(command, 0, "", "")

    def show(self, unit):
        return {"ActiveState": "active" if self.active else "inactive",
                "InvocationID": self.invocation,
                "MainPID": str(self.pid if self.active else 0),
                "ControlGroup": f"/user.slice/{unit}" if self.active else ""}

    def cmdline(self, pid):
        return self.command


class ParentTests(unittest.TestCase):
    def attempted(self, directory: Path, unit: str, ops: FakeOps, *, owned: bool) -> None:
        attempt, owner_path = parent._receipt_names(unit)
        parent.create(attempt, {"unit": unit, "command": ["systemd-run", "--user"]})
        if owned:
            owner = parent.identity(ops, unit, [ops.command])
            owner["allowed_cmdlines"] = [ops.command]
            parent.create(owner_path, owner)

    def test_timeout_after_exact_support_creation_stops_owned_unit(self):
        with tempfile.TemporaryDirectory() as directory:
            unit = parent.TELEMETRY
            command = ["python", "telemetry.py", "--execute"]
            ops = FakeOps(unit, command, timeout_after_start=True)
            with patch.object(parent, "OUT", Path(directory)), self.assertRaisesRegex(
                    RuntimeError, "after exact unit creation"):
                parent.launch_one(ops, unit, ["systemd-run", "--user"], [command], 1)
            self.assertEqual(ops.stops, [unit])
            self.assertTrue((Path(directory) / "parent_support_telemetry_attempt.json").is_file())
            self.assertTrue((Path(directory) / "parent_support_telemetry_owned.json").is_file())
            self.assertFalse((Path(directory) / "parent_support_unresolved.json").exists())

    def test_ambiguous_timeout_never_stops_foreign_process(self):
        with tempfile.TemporaryDirectory() as directory:
            unit = parent.PROMOTION
            ops = FakeOps(unit, ["foreign", "process"], timeout_after_start=True)
            expected = ["python", "promote.py", "--execute"]
            with patch.object(parent, "OUT", Path(directory)), self.assertRaisesRegex(
                    RuntimeError, "ownership unresolved"):
                parent.launch_one(ops, unit, ["systemd-run", "--user"], [expected], 1)
            self.assertEqual(ops.stops, [])
            self.assertTrue((Path(directory) / "parent_support_unresolved.json").is_file())

    def test_stop_rejects_invocation_turnover(self):
        unit = parent.SERVICE
        original = ["python", "launcher.py", "--execute"]
        ops = FakeOps(unit, original)
        owner = parent.identity(ops, unit, [original])
        owner["allowed_cmdlines"] = [original]
        ops.invocation = "b" * 32
        with self.assertRaisesRegex(RuntimeError, "identity ambiguous"):
            parent.stop_owned(ops, owner)
        self.assertEqual(ops.stops, [])

    def test_service_exec_transition_keeps_exact_pid_and_invocation(self):
        unit = parent.SERVICE
        launcher = ["python", "launcher.py", "--execute"]
        server = ["vllm", "serve", "checkpoint"]
        ops = FakeOps(unit, launcher)
        owner = parent.identity(ops, unit, [launcher, server])
        owner["allowed_cmdlines"] = [launcher, server]
        ops.command = server
        self.assertEqual(parent.stop_owned(ops, owner), "stopped_exact")
        self.assertEqual(ops.stops, [unit])

    def test_review_counterexample_active_unowned_never_writes_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            unit = parent.PROMOTION
            ops = FakeOps(unit, ["foreign", "process"])
            with patch.object(parent, "OUT", root):
                self.attempted(root, unit, ops, owned=False)
                parent.create(root / "parent_support_unresolved.json", {"unit": unit})
                with self.assertRaisesRegex(RuntimeError, "Attempt without exact owner"):
                    parent.stop(ops)
                self.assertTrue(ops.active)
                self.assertEqual(ops.stops, [])
                self.assertFalse((root / "parent_support_stop_v3.json").exists())

    def test_terminal_unowned_attempt_remains_unresolved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ops = FakeOps(parent.PROMOTION, ["python", "promote.py"])
            ops.active = False
            with patch.object(parent, "OUT", root):
                self.attempted(root, parent.PROMOTION, ops, owned=False)
                with self.assertRaisesRegex(RuntimeError, "Attempt without exact owner"):
                    parent.stop(ops)
                self.assertFalse((root / "parent_support_stop_v3.json").exists())

    def test_owned_stop_requires_exact_terminal_proof_and_repeats_safely(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            unit = parent.TELEMETRY
            ops = FakeOps(unit, ["python", "telemetry.py"])
            with patch.object(parent, "OUT", root):
                self.attempted(root, unit, ops, owned=True)
                first = parent.stop(ops)
                self.assertEqual(first[unit], "stopped_exact")
                self.assertEqual(parent.stop(ops), first)
                self.assertEqual(ops.stops, [unit])
                receipt = root / "parent_support_stop_v3.json"
                self.assertEqual(len(__import__("json").loads(receipt.read_text())["terminal_proofs"]), 1)
                ops.invocation = "b" * 32
                with self.assertRaisesRegex(RuntimeError, "terminal proof absent"):
                    parent.stop(ops)

    def test_marker_blocks_success_even_after_owned_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            unit = parent.TELEMETRY
            ops = FakeOps(unit, ["python", "telemetry.py"])
            with patch.object(parent, "OUT", root):
                self.attempted(root, unit, ops, owned=True)
                parent.create(root / "parent_support_unresolved.json", {"unit": unit})
                with self.assertRaisesRegex(RuntimeError, "Unresolved ownership marker"):
                    parent.stop(ops)
                self.assertEqual(ops.stops, [unit])
                self.assertFalse((root / "parent_support_stop_v3.json").exists())


if __name__ == "__main__":
    unittest.main()
