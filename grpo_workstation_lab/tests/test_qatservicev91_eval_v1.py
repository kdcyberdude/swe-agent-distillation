"""CPU fault tests for the versioned evaluation service repairs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
import qatservicev91_attest as attest
import qatservicev91_promote as promote
import qatservicev91_eval_parent_support_v1 as parent


class FakeOps:
    def __init__(self, unit=parent.TELEMETRY, current="a" * 32, returned="a" * 32,
                 timeout=False):
        self.unit, self.current, self.returned = unit, current, returned
        self.command = ["python", "telemetry.py", "--execute"]
        self.timeout, self.active = timeout, True
        self.start = 4242
        self.signals = []

    def run(self, argv, *, timeout):
        if self.timeout:
            raise subprocess.TimeoutExpired(argv, timeout)
        return subprocess.CompletedProcess(argv, 0, "",
            f"Running as unit: {self.unit}; invocation ID: {self.returned}\n")

    def show(self, unit):
        return {"ActiveState": "active" if self.active else "inactive",
                "InvocationID": self.current if self.active else "",
                "MainPID": "1234" if self.active else "0",
                "ControlGroup": f"/user.slice/{unit}" if self.active else ""}

    def cmdline(self, pid):
        return self.command

    def start_ticks(self, pid):
        return self.start if self.active else None

    def cgroup_pids(self, cgroup):
        return {1234} if self.active else set()

    def terminate_exact_pid(self, pid, start_ticks):
        if pid != 1234 or start_ticks != self.start:
            raise RuntimeError("foreign PID")
        self.signals.append((pid, start_ticks))
        self.active = False


class QatServiceV8Tests(unittest.TestCase):
    def test_manifest_has_measured_ram_headroom_and_frozen_bindings(self):
        manifest = json.loads((ROOT / "grpo_workstation_lab/experiments/QATSERVICEV91/manifest.json").read_text())
        req = manifest["resource_request"]
        self.assertEqual(manifest["id"], "QATSERVICEV91")
        self.assertEqual(manifest["parent"], "QATSERVICEV90")
        self.assertGreaterEqual(req["host_ram_peak_gib_estimate"], 44)
        self.assertGreaterEqual(req["host_ram_reserve_gib"], 32)
        self.assertEqual(req["physical_gpu_indices"], [0, 1, 5])
        self.assertEqual(req["ports"], [8023])
        self.assertEqual(req["timeout_seconds"], 14400)
        self.assertEqual(req["timeout_stop_seconds"], 90)
        self.assertEqual(req["docker_slots"], 0)
        argv = json.loads(parent.PLAN.read_text())["server_exec_argv"]
        self.assertEqual(argv[argv.index("--max-model-len") + 1], "32768")
        self.assertEqual(argv[argv.index("--max-lora-rank") + 1], "32")
        self.assertEqual(argv[argv.index("--pipeline-parallel-size") + 1], "3")

    def test_frozen_source_plan_and_dormant_unit_preflight(self):
        class Dormant:
            def show(self, unit):
                return {"ActiveState": "inactive", "MainPID": "0",
                        "InvocationID": "", "ControlGroup": ""}
        plan = parent.preflight(Dormant())
        self.assertEqual(len(plan["source_sha256"]), 12)
        self.assertEqual(plan["service_unit"], parent.SERVICE)
        self.assertEqual(plan["parent_support_version"], "v90-eval-1")

    def test_fresh_parent_full_hash_receipt_is_pinned_to_current_file_identity(self):
        relative = "grpo_workstation_lab/experiments/QATSERVICEV91/parent_full_hash_recheck.json"
        path = ROOT / relative
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(attest.launcher.PINNED_SHA256[relative], digest)
        self.assertEqual(json.loads(parent.PLAN.read_text())["source_sha256"][relative], digest)
        receipt = json.loads(path.read_text())
        self.assertEqual(receipt["sha256"], attest.launcher.WEIGHT_SHA256_RECORDED)
        attest.launcher.verify_preflight()

    def test_main_environment_and_per_pid_scope_rule(self):
        main = 1234
        activation = f"GRPO_LAB_QATSERVICEV91_ACTIVATION_CAPTURE_DIR={attest.OUT / 'capture'}".encode()
        pythonpath = f"PYTHONPATH={attest.launcher.SITE}:{attest.launcher.ADAPTERS}".encode()
        attest.verify_activation_environment(main, main, [activation, pythonpath])
        # PP workers have separate exact-PID activation/import receipts in
        # witness.attest_pre and eval-scope; their initial exec env is filtered.
        attest.verify_activation_environment(2345, main, [])
        with self.assertRaisesRegex(RuntimeError, "main launch"):
            attest.verify_activation_environment(main, main, [activation])
        with self.assertRaisesRegex(RuntimeError, "strict capture"):
            attest.verify_activation_environment(2345, main, [b"GRPO_LAB_CAPTURE_DIR=/foreign"])

    def test_compilation_wait_for_zero_or_one_exact_listener(self):
        with patch.object(promote, "listener_count", return_value=0):
            self.assertTrue(promote.pending_compilation(ValueError(promote.NO_LISTENER)))
            self.assertFalse(promote.pending_compilation(RuntimeError(promote.NO_LISTENER)))
        with patch.object(promote, "listener_count", return_value=1):
            self.assertTrue(promote.pending_compilation(ValueError(promote.NO_LISTENER)))
        with patch.object(promote, "listener_count", return_value=2):
            self.assertFalse(promote.pending_compilation(ValueError(promote.NO_LISTENER)))

    def test_promotion_survives_three_compile_pending_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            called = []
            def attempt(_):
                called.append(1)
                if len(called) <= 4:
                    raise ValueError(promote.NO_LISTENER)
                return {"status": "promoted"}
            with patch.object(promote, "OUTPUT", root / "attest.json"), \
                 patch.object(promote, "PROMOTION", root / "promotion.json"), \
                 patch.object(promote, "FAILURE", root / "failure.json"), \
                 patch.object(promote, "source_gate", return_value={"manifest_sha256": "x"}), \
                 patch.object(promote, "one_attempt", side_effect=attempt), \
                 patch.object(promote, "ready_files", return_value=True), \
                 patch.object(promote, "listener_count", return_value=0), \
                 patch.object(promote.time, "sleep"), \
                 patch.object(sys, "argv", ["promote", "--execute"]):
                promote.main()
            self.assertEqual(len(called), 5)
            self.assertFalse((root / "failure.json").exists())

    def test_listener_opens_between_witness_and_count_then_next_attestation_succeeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = []
            def attempt(_):
                calls.append(1)
                if len(calls) <= 3:
                    raise ValueError(promote.NO_LISTENER)
                return {"status": "promoted"}
            with patch.object(promote, "OUTPUT", root / "attest.json"), \
                 patch.object(promote, "PROMOTION", root / "promotion.json"), \
                 patch.object(promote, "FAILURE", root / "failure.json"), \
                 patch.object(promote, "source_gate", return_value={"manifest_sha256": "x"}), \
                 patch.object(promote, "one_attempt", side_effect=attempt), \
                 patch.object(promote, "ready_files", return_value=True), \
                 patch.object(promote, "listener_count", side_effect=[0, 0, 1]), \
                 patch.object(promote.time, "sleep"), \
                 patch.object(sys, "argv", ["promote", "--execute"]):
                promote.main()
            self.assertEqual(len(calls), 4)
            self.assertFalse((root / "failure.json").exists())

    def test_duplicate_listener_and_unrelated_error_fail_closed(self):
        for error, count in ((ValueError(promote.NO_LISTENER), 2),
                             (RuntimeError("foreign listener owner"), 1)):
            with self.subTest(error=repr(error)), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with patch.object(promote, "OUTPUT", root / "attest.json"), \
                     patch.object(promote, "PROMOTION", root / "promotion.json"), \
                     patch.object(promote, "FAILURE", root / "failure.json"), \
                     patch.object(promote, "source_gate", return_value={"manifest_sha256": "x"}), \
                     patch.object(promote, "one_attempt", side_effect=error) as attempt, \
                     patch.object(promote, "ready_files", return_value=True), \
                     patch.object(promote, "listener_count", return_value=count), \
                     patch.object(promote.time, "sleep"), \
                     patch.object(sys, "argv", ["promote", "--execute"]):
                    with self.assertRaisesRegex(RuntimeError, "promotion failed"):
                        promote.main()
                self.assertEqual(attempt.call_count, 3)
                self.assertTrue((root / "failure.json").exists())
                self.assertFalse((root / "promotion.json").exists())

    def test_python_prefixed_exec_and_cleared_invocation_terminal(self):
        ops = FakeOps(unit=parent.SERVICE)
        ops.command = [str(ROOT / "benchmarks/.venv/bin/python"), "vllm", "serve"]
        owner = parent.identity(ops, parent.SERVICE, [ops.command], invocation="a" * 32)
        owner["allowed_cmdlines"] = [ops.command]
        self.assertEqual(owner["main_start_ticks"], 4242)
        self.assertEqual(parent.stop_owned(ops, owner), "signaled_exact_pid_terminal")
        self.assertEqual(ops.signals, [(1234, 4242)])
        self.assertEqual(parent.stop_owned(ops, owner), "already_terminal")

    def test_live_turnover_and_pid_reuse_cannot_be_signaled(self):
        ops = FakeOps()
        owner = parent.identity(ops, ops.unit, [ops.command], invocation="a" * 32)
        owner["allowed_cmdlines"] = [ops.command]
        ops.current = "b" * 32
        with self.assertRaisesRegex(RuntimeError, "identity ambiguous"):
            parent.stop_owned(ops, owner)
        self.assertEqual(ops.signals, [])
        ops.current = "a" * 32
        ops.start = 9999
        with self.assertRaisesRegex(RuntimeError, "start"):
            parent.stop_owned(ops, owner)
        self.assertEqual(ops.signals, [])

    def test_returned_a_current_b_and_timeout_never_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ops = FakeOps(current="b" * 32)
            with patch.object(parent, "OUT", root):
                with self.assertRaisesRegex(RuntimeError, "ownership unresolved"):
                    parent.launch_one(ops, ops.unit, ["systemd-run"], [ops.command], 1)
            self.assertEqual(ops.signals, [])
            self.assertFalse((root / "parent_support_telemetry_owned.json").exists())
            self.assertTrue((root / "parent_support_unresolved.json").exists())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ops = FakeOps(current="b" * 32, timeout=True)
            with patch.object(parent, "OUT", root):
                with self.assertRaisesRegex(RuntimeError, "ownership unresolved"):
                    parent.launch_one(ops, ops.unit, ["systemd-run"], [ops.command], 1)
            self.assertEqual(ops.signals, [])
            self.assertFalse((root / "parent_support_telemetry_owned.json").exists())

    def test_cleared_invocation_requires_dead_original_and_empty_cgroup(self):
        ops = FakeOps()
        owner = parent.identity(ops, ops.unit, [ops.command], invocation="a" * 32)
        ops.active = False
        parent.terminal_owned(ops, owner)
        ops.start = owner["main_start_ticks"]
        with patch.object(ops, "start_ticks", return_value=ops.start):
            with self.assertRaisesRegex(RuntimeError, "terminal proof absent"):
                parent.terminal_owned(ops, owner)
        with patch.object(ops, "cgroup_pids", return_value={777}):
            with self.assertRaisesRegex(RuntimeError, "terminal proof absent"):
                parent.terminal_owned(ops, owner)


if __name__ == "__main__":
    unittest.main()
