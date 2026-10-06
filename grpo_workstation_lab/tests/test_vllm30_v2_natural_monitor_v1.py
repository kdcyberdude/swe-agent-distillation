"""CPU safety tests for the exact-unit V2 natural monitor."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "orchestration"))
import vllm30_v2_natural_monitor_v1 as monitor  # noqa: E402


class FakeSystem:
    def __init__(self, free=4096):
        self.free = free
        self.stops = []
        self.pid = 12345
        self.start = int(time.monotonic() * os.sysconf("SC_CLK_TCK"))
        self.cgroup = (f"/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/"
                       f"app.slice/{monitor.UNIT}")

    def properties(self):
        return {"ActiveState": "active", "InvocationID": "bound-invocation",
                "ControlGroup": self.cgroup, "MainPID": str(self.pid)}

    def identity(self, pid, cgroup):
        return self.start if pid == self.pid and cgroup == self.cgroup else None

    def health(self, cgroup):
        return None

    def free_and_processes(self, cgroup):
        return {index: self.free for index in monitor.INDICES}, {
            uuid: [{"pid": self.pid, "start_ticks": self.start}] for uuid in monitor.UUIDS}

    def stop(self, invocation, cgroup):
        self.stops.append((invocation, cgroup))


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = Path(self.temp.name)
        self.patch_out = patch.object(monitor, "OUT", self.out)
        self.patch_bound = patch.object(monitor, "bound_launch", return_value=(12345, "abc"))
        self.patch_out.start()
        self.patch_bound.start()

    def tearDown(self):
        self.patch_bound.stop()
        self.patch_out.stop()
        self.temp.cleanup()

    def test_healthy_unit_keeps_running_with_exact_binding(self):
        system = FakeSystem()
        instance = monitor.Monitor(system)
        self.assertTrue(instance.tick())
        self.assertEqual(system.stops, [])
        saved = json.loads((self.out / "monitor_receipts/unit.json").read_text())
        self.assertEqual(saved["main_pid"], system.pid)
        self.assertEqual(saved["invocation_id"], "bound-invocation")

    def test_low_free_memory_stops_only_owned_invocation(self):
        system = FakeSystem(free=2047)
        self.assertFalse(monitor.Monitor(system).tick())
        self.assertEqual(system.stops, [("bound-invocation", system.cgroup)])
        saved = json.loads((self.out / "monitor_receipts/stop.json").read_text())
        self.assertEqual(saved["reason"], "selected_gpu_free_below_2gib")
        self.assertEqual(saved["status"], "stopped")

    def test_replacement_main_pid_is_not_stopped(self):
        system = FakeSystem()
        instance = monitor.Monitor(system)
        self.assertTrue(instance.tick())
        system.pid = 87654
        with self.assertRaisesRegex(RuntimeError, "live unit identity differs"):
            instance.tick()
        self.assertEqual(system.stops, [])

    def test_restarted_monitor_finishes_persisted_stop_intent(self):
        system = FakeSystem()
        first = monitor.Monitor(system)
        self.assertTrue(first.tick())
        first.record("stop.json", reason="earlier_pressure", status="intent")
        resumed = monitor.Monitor(system)
        self.assertFalse(resumed.tick())
        self.assertEqual(system.stops, [("bound-invocation", system.cgroup)])
        saved = json.loads((self.out / "monitor_receipts/stop.json").read_text())
        self.assertEqual(saved["status"], "stopped")
        self.assertEqual(saved["reason"], "earlier_pressure")

    def test_health_exception_stops_exact_unit(self):
        system = FakeSystem()
        def broken_health(_):
            raise OSError("simulated cgroup read failure")
        system.health = broken_health
        with self.assertRaisesRegex(OSError, "simulated cgroup"):
            monitor.Monitor(system).run()
        self.assertEqual(system.stops, [("bound-invocation", system.cgroup)])
        saved = json.loads((self.out / "monitor_receipts/stop.json").read_text())
        self.assertEqual(saved["reason"], "monitor_exception_OSError")

    def test_stale_unit_receipt_never_stops_replacement_invocation(self):
        system = FakeSystem()
        first = monitor.Monitor(system)
        self.assertTrue(first.tick())
        original = system.properties
        system.properties = lambda: dict(original(), InvocationID="replacement-invocation")
        with self.assertRaisesRegex(RuntimeError, "persisted unit binding differs"):
            monitor.Monitor(system).run()
        self.assertEqual(system.stops, [])

    def test_telemetry_heartbeat_missing_stops_after_grace(self):
        system = FakeSystem()
        system.start -= 31 * os.sysconf("SC_CLK_TCK")
        self.assertFalse(monitor.Monitor(system).tick())
        self.assertEqual(system.stops, [("bound-invocation", system.cgroup)])
        saved = json.loads((self.out / "monitor_receipts/stop.json").read_text())
        self.assertEqual(saved["reason"], "telemetry_heartbeat_missing")


if __name__ == "__main__":
    unittest.main()
