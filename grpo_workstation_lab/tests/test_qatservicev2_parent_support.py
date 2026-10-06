"""CPU fault injection for QATSERVICEV2 parent-owned support launches."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
import qatservicev2_parent_support as parent  # noqa: E402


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
                "InvocationID": self.invocation if self.active else "",
                "MainPID": str(self.pid if self.active else 0),
                "ControlGroup": f"/user.slice/{unit}" if self.active else ""}

    def cmdline(self, pid):
        return self.command


class ParentTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
