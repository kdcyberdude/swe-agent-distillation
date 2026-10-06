"""CPU-only CHANNEL3 diagnostic contract; no service or GPU action."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
ADAPTERS = ROOT / "openscience_workstation_lab/adapters"
sys.path.insert(0, str(ADAPTERS))
import agentic_fp8_channel_diagnostic_v1 as probe  # noqa: E402


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(probe.MANIFEST.read_text())

    def test_manifest_source_pin_and_dry_run(self):
        self.assertEqual(probe.validate(self.manifest), 75617)
        data = json.loads(subprocess.check_output([
            sys.executable, str(ADAPTERS / "agentic_fp8_channel_diagnostic_v1.py"), "--dry-run"], text=True))
        self.assertEqual(data["unit"], "grpo-lab-agenticfp8channel3.service")
        self.assertEqual(data["long_raw_content_tokens"], 75617)
        self.assertEqual(data["lease_command"], [sys.executable,
            str(ROOT / "grpo_workstation_lab/orchestration/lease_run.py"), str(probe.MANIFEST)])
        req = self.manifest["resource_request"]
        self.assertEqual(req["physical_gpu_indices"], [2, 3, 4])
        self.assertEqual(req["ports"], [8033])
        self.assertEqual((req["timeout_seconds"], req["timeout_stop_seconds"]), (900, 20))
        self.assertEqual(self.manifest["accounting_reservation_seconds"], 930)
        self.assertEqual(self.manifest["request_plan"]["tool"]["max_tokens"], 512)

    def test_source_and_manifest_drift_fail_closed(self):
        with patch.dict(probe.PINNED, {
                "openscience_workstation_lab/adapters/agentic_fp8_channel_protocol_v1.py": "0" * 64}):
            with self.assertRaisesRegex(RuntimeError, "Source drift"):
                probe.validate(self.manifest)
        changed = json.loads(probe.MANIFEST.read_text())
        changed["resource_request"]["ports"] = [8000]
        with self.assertRaisesRegex(RuntimeError, "Diagnostic manifest drift"):
            probe.validate(changed)

    def test_long_observed_prompt_ids_and_output_gate(self):
        result = {"cases": {"long": {}}}
        response = {"id": "long-id", "prompt_token_ids": [1] * 75000,
                    "usage": {"prompt_tokens": 75000, "completion_tokens": 1},
                    "choices": [{"finish_reason": "length", "stop_reason": None,
                                 "token_ids": [2], "message": {"content": None}}]}
        probe.assess_long(response, result)
        self.assertEqual(result["cases"]["long"]["prompt_token_ids_count"], 75000)
        response["usage"]["prompt_tokens"] = 74999
        with self.assertRaisesRegex(RuntimeError, "threshold unmet"):
            probe.assess_long(response, result)

    def test_tool_complete_vs_channel2_length_case(self):
        result = {"cases": {"tool": {}}}
        response = {"id": "tool-id", "usage": {"prompt_tokens": 300, "completion_tokens": 2},
                    "choices": [{"finish_reason": "stop", "stop_reason": None, "token_ids": [7, 8],
                                 "message": {"tool_calls": [{"id": "call_1", "type": "function",
                                     "function": {"name": "noop", "arguments": "{}"}}]}}]}
        probe.assess_tool(response, result)
        self.assertEqual(result["cases"]["tool"]["completion_token_ids_count"], 2)
        response["choices"][0]["finish_reason"] = "length"
        with self.assertRaisesRegex(RuntimeError, "did not complete"):
            probe.assess_tool(response, result)
        response["choices"][0]["finish_reason"] = "stop"
        response["choices"][0]["message"]["tool_calls"][0]["id"] = ""
        with self.assertRaisesRegex(RuntimeError, "did not complete"):
            probe.assess_tool(response, result)

    def test_send_case_preserves_exact_raw_request_and_response(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "manifest.json"
            manifest_path.write_text(json.dumps(self.manifest))
            raw = json.dumps({"id": "tool-id", "usage": {"completion_tokens": 2},
                "choices": [{"token_ids": [7, 8], "stop_reason": None}]}).encode()
            class HttpResponse:
                def __enter__(self):
                    return self
                def __exit__(self, *_args):
                    return False
                def read(self, _size):
                    return raw
            result = {"cases": {}}
            with patch.object(probe, "MANIFEST", manifest_path), patch.object(
                    probe.urllib.request, "urlopen", return_value=HttpResponse()):
                response = probe.send_case("tool", {"model": "fake", "max_tokens": 512}, 1, result)
            self.assertEqual(response["choices"][0]["token_ids"], [7, 8])
            self.assertEqual((Path(directory) / "tool_response.json").read_bytes(), raw)
            self.assertEqual(json.loads((Path(directory) / "tool_request.json").read_text())["max_tokens"], 512)

    def test_pending_review_prevents_server(self):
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
                self.assertEqual(json.loads((Path(directory) / "probe_result.json").read_text())["status"], "failed")

    def test_failed_long_gate_never_sends_tool(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(self.manifest))
            (root / "swap").write_text("0")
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
            calls = []
            def send(name, _request, _timeout, result):
                calls.append(name)
                result["cases"][name] = {}
                return {"id": "long-id", "prompt_token_ids": [1] * 74999,
                        "usage": {"prompt_tokens": 74999, "completion_tokens": 1},
                        "choices": [{"token_ids": [2], "finish_reason": "length"}]}
            with patch.object(probe, "MANIFEST", manifest_path), patch.object(
                    probe, "reviewed"), patch.object(probe, "snapshot", return_value={}), \
                 patch.object(probe, "owned_lease"), patch.object(probe, "cgroup_swap_path", return_value=root / "swap"), \
                 patch.object(probe.prior.base, "gpu_rows", return_value=[{"free_mib": "24066"}] * 3), \
                 patch.object(probe.prior.base, "http_json", return_value={"data": [{"id": "agentic-27b-fp8-channel"}]}), \
                 patch.object(probe.subprocess, "Popen", return_value=Process()), \
                 patch.object(probe.threading, "Thread", return_value=Thread()), \
                 patch.object(probe, "send_case", side_effect=send), \
                 patch.object(probe.os, "killpg"):
                with self.assertRaisesRegex(RuntimeError, "threshold unmet"):
                    probe.execute(self.manifest, 75617)
            self.assertEqual(calls, ["long"])


if __name__ == "__main__":
    unittest.main()
