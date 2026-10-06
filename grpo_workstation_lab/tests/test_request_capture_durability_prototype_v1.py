"""Offline CPU fixtures. No actor/runtime provenance is asserted."""
from dataclasses import replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "adapters/request_capture_durability_prototype_v1.py"
SPEC = importlib.util.spec_from_file_location("durability_prototype", SOURCE)
D = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = D
SPEC.loader.exec_module(D)


class DurabilityPrototype(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.artifact = Path(self.tmp.name) / "OFFLINE_CPU_FIXTURE"
        self.artifact.mkdir()
        (self.artifact / "capture").mkdir(mode=0o700)
        self.manifest = self.artifact / "manifest.json"
        self.manifest.write_text(json.dumps({"id": self.artifact.name, "root_authorized_once": True,
            "source_sha256": {str(SOURCE.relative_to(D.ROOT)): hashlib.sha256(SOURCE.read_bytes()).hexdigest()}}))
        self.binding = D.Binding(str(self.manifest), hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
                                 "offline-external-native-id", "a" * 32, os.getpid(), "b" * 16, "c" * 32, 2)
        self.root = self.binding.root

    def rows(self):
        writer = D.register_worker(self.binding)
        payloads = {}
        for position, token in enumerate([7, 8]):
            raw_name = f"current-head-raw-{os.getpid()}-{self.binding.digest}-{position}.json"
            raw = {"kind": D.RECORD_KINDS[0], "native_request_id": self.binding.native_request_id,
                   "pid": os.getpid(), "position": position, "selected_token_id": token, "ordinary_extra": 1.25}
            for kind, record_kind in zip(D.KINDS, D.RECORD_KINDS, strict=True):
                row = dict(raw, kind=record_kind)
                if kind == "worker":
                    row.pop("selected_token_id")
                    row["sampled_token_id"] = token
                if kind == "current-head-worker":
                    row.update(raw_current_receipt=raw_name,
                               raw_current_receipt_sha256=hashlib.sha256(D._payload(raw)).hexdigest())
                name = writer.write(kind, self.binding.native_request_id, position, row)
                payloads[name] = D._payload(row)
        return writer, payloads

    def test_exact_bytes_three_per_action_sync_and_frontend_order(self):
        with patch.object(D.os, "fsync", wraps=os.fsync) as sync:
            writer, payloads = self.rows()
            self.assertEqual(sync.call_count, 2)  # Registration file and directory; zero token fsync.
            for name, payload in payloads.items():
                self.assertEqual((self.root / name).read_bytes(), payload)
            events = []
            real_sync = D.os.fsync
            with patch.object(D.os, "fsync", side_effect=lambda fd: (events.append("fsync"), real_sync(fd))[-1]):
                D.publish_after_drain(self.binding, [7, 8], "stop", lambda: events.append("terminal"), lambda: events.append("queue"))
            self.assertEqual(events, ["fsync"] * 9 + ["terminal", "queue"])
            row = D.verify_drain(self.binding, [7, 8], "stop")
            self.assertEqual(row["record_count"], 6)

    def test_cross_process_frontend_has_no_worker_memory_dependency(self):
        self.rows()
        with patch.object(D.os, "getpid", return_value=os.getpid() + 1000):
            D.drain_before_terminal(self.binding, [7, 8], "length")
            D.verify_drain(self.binding, [7, 8], "length")

    def test_exact_duplicate_preserves_original_and_drain_replay_rejected(self):
        writer, payloads = self.rows()
        name = next(iter(payloads))
        row = json.loads(payloads[name])
        with self.assertRaises(FileExistsError):
            writer.write("current-head-raw", self.binding.native_request_id, 0, row)
        self.assertEqual((self.root / name).read_bytes(), payloads[name])
        D.drain_before_terminal(self.binding, [7, 8], "stop")
        with self.assertRaises(FileExistsError):
            D.drain_before_terminal(self.binding, [7, 8], "stop")

    def test_every_pending_or_directory_sync_failure_prevents_terminal_and_queue(self):
        self.rows()
        for fail_at in range(1, 10):
            events = []
            count = 0
            original = os.fsync
            def fail(fd):
                nonlocal count
                count += 1
                if count == fail_at:
                    raise OSError("injected fsync failure")
                return original(fd)
            with patch.object(D.os, "fsync", side_effect=fail), self.assertRaises(OSError):
                D.publish_after_drain(self.binding, [7, 8], "stop", lambda: events.append("terminal"), lambda: events.append("queue"))
            self.assertEqual(events, [])
            self.assertFalse((self.root / f"durability-drain-{self.binding.digest}.json").exists())

    def test_missing_extra_other_owner_or_changed_action_fail_closed(self):
        _, payloads = self.rows()
        name = next(iter(payloads))
        path = self.root / name
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing or extra"):
            D.drain_before_terminal(self.binding, [7, 8], "stop")
        path.write_bytes(payloads[name]); path.chmod(0o600)
        extra = self.root / f"worker-{os.getpid()+1}-{self.binding.digest}-0.json"
        extra.write_text("{}"); extra.chmod(0o600)
        with self.assertRaisesRegex(ValueError, "missing or extra"):
            D.drain_before_terminal(self.binding, [7, 8], "stop")
        extra.unlink()
        with self.assertRaisesRegex(ValueError, "action differs"):
            D.drain_before_terminal(self.binding, [7, 9], "stop")
        with self.assertRaisesRegex(ValueError, "registration"):
            D.drain_before_terminal(replace(self.binding, request_nonce="d" * 32), [7, 8], "stop")

    def test_failed_warmup_unregistered_and_unpinned_paths_cannot_qualify(self):
        with self.assertRaises(FileNotFoundError):
            D.RegisteredWriter(self.binding)
        with self.assertRaises(FileNotFoundError):
            D.verify_drain(self.binding, [7, 8], "stop")
        with self.assertRaisesRegex(ValueError, "external PP2"):
            D.register_worker(replace(self.binding, native_request_id="_warmup_0_"))
        with self.assertRaisesRegex(ValueError, "manifest"):
            D.register_worker(replace(self.binding, manifest_sha256="0" * 64))
        self.rows()
        for reason in ("abort", "error", "repetition", None):
            with self.assertRaisesRegex(ValueError, "cannot qualify"):
                D.drain_before_terminal(self.binding, [7, 8], reason)
        with self.assertRaisesRegex(ValueError, "registered"):
            D.RegisteredWriter(self.binding).write("terminal", self.binding.native_request_id, 0, {})

    def test_original_record_mutation_after_drain_rejected_by_verifier(self):
        _, payloads = self.rows()
        D.drain_before_terminal(self.binding, [7, 8], "stop")
        name = next(iter(payloads))
        (self.root / name).write_bytes(payloads[name].replace(b"1.25", b"1.26"))
        with self.assertRaises(ValueError):
            D.verify_drain(self.binding, [7, 8], "stop")


if __name__ == "__main__":
    unittest.main()
