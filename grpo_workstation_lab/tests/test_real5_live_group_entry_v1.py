"""CPU-only manifest and dependency-injection tests for REAL5 entrypoint."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import real5_live_group_entry_v1 as entry


class FakeService:
    def __init__(self, *, unit, config_path, base_url, expected_gpu_uuids, resident=True):
        self.unit = unit
        self.config_path = config_path
        self.base_url = base_url
        self.expected_gpu_uuids = expected_gpu_uuids
        self.resident = resident
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return {"observed_live": True, "unit": self.unit,
                "config_sha256": entry._sha(self.config_path), "port": 8021,
                "invocation_id": "inv-1", "endpoint_owner_pid": 100,
                "workers": [{"uuid": x} for x in self.expected_gpu_uuids],
                "resident_weight_identity_verified": self.resident}


class EntryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.now = datetime(2026, 9, 29, tzinfo=timezone.utc)
        self.config = self.root / "server.json"
        self.config.write_text('{"argv": []}')
        self.manifest = {
            "schema_version": 1, "task_number": 5, "instance_id": entry.controller.TASK,
            "source_sha256": {p: entry._sha(entry.LAB / p) for p in entry.PINNED_SOURCES},
            "server_config": str(self.config), "server_config_sha256": entry._sha(self.config),
            "base_url": "http://127.0.0.1:8021/v1", "service_unit": "real5.service",
            "expected_gpu_uuids": ["GPU-a", "GPU-b", "GPU-c"],
            "docker_slots": 1, "lease_id": "lease-1", "holder_id": "holder-1",
            "parent_stop_command": ["systemctl", "--user", "stop", "real5.service"],
            "group_dir": str(entry.LAB / "experiments" / "REAL5_ENTRY_CPU_TEST_DO_NOT_CREATE"),
            "lease_deadline_utc": (self.now + timedelta(seconds=7000)).isoformat(),
        }
        self.path = self.root / "launch.json"

    def save(self):
        self.path.write_text(json.dumps(self.manifest))
        return self.path

    def test_source_and_selection_pins_checked_before_live_access(self):
        self.save()
        preflight, _, _ = entry.preflight(self.path, now=self.now)
        self.assertEqual(preflight["instance_id"], entry.controller.TASK)
        self.manifest["source_sha256"]["configs/next_group_selection.json"] = "0" * 64
        self.save()
        with self.assertRaisesRegex(ValueError, "source pin drift"):
            entry.run(self.path, now=self.now, capture_gate_witness=lambda *_: None,
                      service_factory=lambda **_: self.fail("live factory called"))

    def test_short_lease_and_bad_task_fail_before_live_access(self):
        self.manifest["lease_deadline_utc"] = (self.now + timedelta(seconds=6119)).isoformat()
        self.save()
        with self.assertRaisesRegex(ValueError, "lease too short"):
            entry.preflight(self.path, now=self.now)
        self.manifest["lease_deadline_utc"] = (self.now + timedelta(seconds=7000)).isoformat()
        self.manifest["instance_id"] = "wrong"
        self.save()
        with self.assertRaisesRegex(ValueError, "canonical #5"):
            entry.preflight(self.path, now=self.now)

    def test_missing_capture_gate_never_queries_service(self):
        self.save()
        with self.assertRaisesRegex(ValueError, "complete-capture admission witness unavailable"):
            entry.run(self.path, now=self.now,
                      service_factory=lambda **_: self.fail("live factory called"))

    def test_resident_and_capture_gates_fail_before_collect(self):
        self.save()
        with self.assertRaisesRegex(ValueError, "resident-weight"):
            entry.run(self.path, now=self.now, capture_gate_witness=lambda *_: {"complete_capture_gate_verified": True},
                      service_factory=lambda **kw: FakeService(**kw, resident=False),
                      collect=lambda **_: self.fail("collect called"))
        with self.assertRaisesRegex(ValueError, "complete-capture gate not established"):
            entry.run(self.path, now=self.now, capture_gate_witness=lambda *_: {},
                      service_factory=FakeService, collect=lambda **_: self.fail("collect called"))

    def test_three_worker_drift_fails_before_collect(self):
        self.save()
        class Drifted(FakeService):
            def __call__(self):
                result = super().__call__()
                result["workers"][2]["uuid"] = "GPU-other"
                return result
        with self.assertRaisesRegex(ValueError, "live PP3 service identity"):
            entry.run(self.path, now=self.now,
                      capture_gate_witness=lambda *_: {"complete_capture_gate_verified": True},
                      service_factory=Drifted, collect=lambda **_: self.fail("collect called"))

    def test_same_service_object_is_preflighted_and_forwarded(self):
        self.save()
        services = []
        def factory(**kw):
            service = FakeService(**kw)
            services.append(service)
            return service
        def collect(**kw):
            self.assertIs(kw["service_witness"], services[0])
            self.assertEqual(kw["service_witness"]()["workers"][0]["uuid"], "GPU-a")
            self.assertEqual(kw["service_witness"]()["workers"][0]["uuid"], "GPU-a")
            self.assertEqual(kw["group_dir"], Path(self.manifest["group_dir"]))
            self.assertEqual(kw["base_url"], self.manifest["base_url"])
            self.assertEqual(kw["server_config"], self.config)
            self.assertIsNotNone(kw["docker_witness"])
            self.assertIsNotNone(kw["docker_cleanup"])
            return {"status": "cpu_fake"}
        result = entry.run(self.path, now=self.now,
                           capture_gate_witness=lambda *_: {"complete_capture_gate_verified": True},
                           service_factory=factory, docker_factory=lambda: object(),
                           cleanup_factory=lambda: object(), collect=collect)
        self.assertEqual(result["status"], "cpu_fake")
        self.assertEqual(len(services), 1)
        self.assertEqual(services[0].calls, 3)


if __name__ == "__main__":
    unittest.main()
