"""CPU-only contract checks for CHANNEL2; no GPU or systemd launch."""

import json
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
ADAPTERS = ROOT / "openscience_workstation_lab/adapters"
sys.path.insert(0, str(ADAPTERS))
import agentic_fp8_channel_protocol_v1 as probe  # noqa: E402


class ProtocolContractTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(probe.MANIFEST.read_text())

    def test_frozen_manifest_long_prompt_and_lease_dry_run(self):
        self.assertEqual(probe.validate(self.manifest), 75617)
        output = json.loads(subprocess.check_output([
            sys.executable, str(ADAPTERS / "agentic_fp8_channel_protocol_v1.py"), "--dry-run"], text=True))
        self.assertEqual(output["long_raw_content_tokens"], 75617)
        self.assertEqual(output["unit"], "grpo-lab-agenticfp8channel2.service")
        self.assertEqual(output["lease_command"], [sys.executable,
            str(ROOT / "grpo_workstation_lab/orchestration/lease_run.py"), str(probe.MANIFEST)])
        req = self.manifest["resource_request"]
        self.assertEqual(req["physical_gpu_indices"], [2, 3, 4])
        self.assertEqual(req["ports"], [8032])
        self.assertEqual(req["timeout_seconds"], 900)
        self.assertEqual(req["timeout_stop_seconds"], 20)
        self.assertEqual(self.manifest["internal_deadline_seconds"], 840)
        self.assertEqual(self.manifest["cleanup_budget_seconds"], 20)
        self.assertEqual(self.manifest["accounting_reservation_seconds"], 930)
        lease_path = ROOT / "grpo_workstation_lab/orchestration/lease_run.py"
        spec = importlib.util.spec_from_file_location("channel2_lease_runner", lease_path)
        lease = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lease)
        self.assertIn("--property=TimeoutStopSec=20", lease.systemd_command(self.manifest))
        self.assertEqual(req["per_gpu_reserve_gib"], 2)
        self.assertNotIn(6, req["physical_gpu_indices"])
        self.assertEqual(self.manifest["server_argv"][self.manifest["server_argv"].index("--max-model-len") + 1], "262144")

    def test_source_and_resource_drift_fail_closed(self):
        with patch.dict(probe.PINNED_SOURCES, {"models/agentic-27b/tokenizer.json": "0" * 64}):
            with self.assertRaisesRegex(RuntimeError, "Source drift"):
                probe.validate(self.manifest)
        for field, value in (("ports", [8000]), ("cpu_threads", 4),
                             ("host_ram_reserve_gib", 16), ("timeout_seconds", 1200),
                             ("timeout_stop_seconds", 90)):
            with self.subTest(field=field):
                changed = json.loads(probe.MANIFEST.read_text())
                changed["resource_request"][field] = value
                with self.assertRaisesRegex(RuntimeError, "Protocol manifest drift"):
                    probe.validate(changed)

    def test_pending_review_writes_error_without_server(self):
        with tempfile.TemporaryDirectory() as directory:
            pending = dict(self.manifest)
            pending["admission"] = "candidate_pending_independent_review"
            manifest_path = Path(directory) / "manifest.json"
            manifest_path.write_text(json.dumps(pending))
            with patch.object(probe, "MANIFEST", manifest_path), patch.object(
                    probe.subprocess, "Popen") as popen:
                with self.assertRaisesRegex(RuntimeError, "Independent review gate"):
                    probe.execute(pending, 75617)
                popen.assert_not_called()
                receipt = json.loads((Path(directory) / "probe_result.json").read_text())
                self.assertEqual(receipt["status"], "failed")
                self.assertIn("Independent review gate", receipt["error"])

    def test_final_tool_and_long_response_gates(self):
        result = {"cases": {}}
        responses = {
            "final": {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 20, "completion_tokens": 32}},
            "tool": {"choices": [{"message": {"tool_calls": [{"id": "call_1",
                "type": "function", "function": {"name": "noop", "arguments": "{}"}}]},
                "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 40, "completion_tokens": 45}},
            "long": {"choices": [{"message": {"content": None}, "finish_reason": "length"}],
                     "usage": {"prompt_tokens": 75640, "completion_tokens": 16}},
        }
        for name in ("final", "tool", "long"):
            with patch.object(probe, "post", return_value={"response": responses[name]}):
                probe.checked_case(name, {"messages": []}, 10, result)
        self.assertEqual(set(result["cases"]), {"final", "tool", "long"})
        responses["long"]["usage"]["prompt_tokens"] = 74999
        with patch.object(probe, "post", return_value={"response": responses["long"]}):
            with self.assertRaisesRegex(RuntimeError, "threshold unmet"):
                probe.checked_case("long", {"messages": []}, 10, result)

    def test_named_tool_rejects_missing_id_wrong_type_and_wrong_finish_reason(self):
        good = {"choices": [{"message": {"tool_calls": [{"id": "call_1",
            "type": "function", "function": {"name": "noop", "arguments": "{}"}}]},
            "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 8}}
        for change in (lambda x: x["choices"][0]["message"]["tool_calls"][0].update(id=""),
                       lambda x: x["choices"][0]["message"]["tool_calls"][0].update(type="other"),
                       lambda x: x["choices"][0].update(finish_reason="tool_calls")):
            with self.subTest(change=change):
                bad = json.loads(json.dumps(good))
                change(bad)
                with patch.object(probe, "post", return_value={"response": bad}):
                    with self.assertRaisesRegex(RuntimeError, "No valid noop tool call"):
                        probe.checked_case("tool", {"messages": []}, 10, {"cases": {}})

    def test_http_hard_deadline(self):
        def hang(*_args, **_kwargs):
            time.sleep(0.2)
        with patch.object(probe.urllib.request, "urlopen", side_effect=hang):
            with self.assertRaisesRegex(TimeoutError, "hard deadline"):
                probe.post({"model": "fake", "messages": []}, 0.02)

    def test_monitor_stops_on_gpu_reserve(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "swap").write_text("0")
            (root / "server.log").write_text("")
            class Process:
                pid = 123
                def poll(self):
                    return None
            fault = []
            with patch.object(probe.base, "gpu_rows", return_value=[{"free_mib": "2047"}] * 3), \
                 patch.object(probe.base, "worker_processes", return_value=[]), \
                 patch.object(probe.os, "killpg") as kill:
                probe.monitor(Process(), threading.Event(), fault, root / "metrics.jsonl",
                              root / "server.log", root / "swap", 0)
                self.assertIn("reserve breached", fault[0])
                kill.assert_called_once_with(123, probe.signal.SIGTERM)

    def test_receipt_write_failure_still_stops_owned_server(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "manifest.json"
            manifest_path.write_text(json.dumps(self.manifest))
            (Path(directory) / "swap").write_text("0")
            class Process:
                pid = 123
                returncode = None
                def poll(self):
                    return self.returncode
                def wait(self, timeout):
                    self.returncode = 0
            class Thread:
                def start(self):
                    pass
                def join(self, timeout):
                    pass
                def is_alive(self):
                    return False
            process = Process()
            real_save = probe.save
            calls = []
            def flaky_save(result, *, create):
                calls.append(result["cleanup_state"] if "cleanup_state" in result else "running")
                if len(calls) == 2:
                    raise OSError("receipt disk failure")
                real_save(result, create=create)
            with patch.object(probe, "MANIFEST", manifest_path), \
                 patch.object(probe, "reviewed"), patch.object(probe, "snapshot", return_value={}), \
                 patch.object(probe, "owned_lease"), \
                 patch.object(probe.base, "gpu_rows", return_value=[{"free_mib": "24066"}] * 3), \
                 patch.object(probe, "cgroup_swap_path", return_value=Path(directory) / "swap"), \
                 patch.object(probe.subprocess, "Popen", return_value=process), \
                 patch.object(probe.threading, "Thread", return_value=Thread()), \
                 patch.object(probe.base, "http_json", return_value={"data": [{"id": "agentic-27b-fp8-channel"}]}), \
                 patch.object(probe, "checked_case", side_effect=RuntimeError("fake case failure")), \
                 patch.object(probe, "save", side_effect=flaky_save), \
                 patch.object(probe.os, "killpg") as kill:
                with self.assertRaisesRegex(RuntimeError, "fake case failure"):
                    probe.execute(self.manifest, 75617)
                kill.assert_called_once_with(123, probe.signal.SIGTERM)
                receipt = json.loads((Path(directory) / "probe_result.json").read_text())
                self.assertEqual(receipt["cleanup_state"], "stopped")
                self.assertIn("receipt disk failure", receipt["receipt_error"])


if __name__ == "__main__":
    unittest.main()
