"""CPU-only contract checks for the proposed auto bash protocol probe."""

import ast
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[2]
ADAPTERS = ROOT / "openscience_workstation_lab/adapters"
sys.path.insert(0, str(ADAPTERS))
import agentic_fp8_auto_bash_probe_v1 as probe  # noqa: E402


class AutoBashTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = Tokenizer.from_file(str(ROOT / "models/agentic-27b/tokenizer.json"))

    def response(self, raw, *, finish="stop", args='{"command":"pwd"}'):
        ids = self.tokenizer.encode(raw, add_special_tokens=False).ids
        return {"id": "test", "usage": {"completion_tokens": len(ids)},
                "choices": [{"finish_reason": finish, "stop_reason": None,
                    "token_ids": ids, "message": {"tool_calls": [
                        {"id": "call_1", "type": "function", "function":
                         {"name": "bash", "arguments": args}}]}}]}

    def test_manifest_and_dry_run(self):
        manifest = json.loads(probe.MANIFEST.read_text())
        probe.validate(manifest)
        dry = json.loads(subprocess.check_output([
            sys.executable, str(ADAPTERS / "agentic_fp8_auto_bash_probe_v1.py"), "--dry-run"], text=True))
        self.assertEqual(dry["admission"], "candidate_pending_independent_review")
        self.assertEqual(dry["request_plan"]["max_tokens"], 512)
        self.assertEqual(dry["request_plan"]["tool_choice"], "auto")
        self.assertEqual(manifest["resource_request"]["ports"], [8035])
        self.assertEqual(dry["server_argv"][2], str(ROOT / "models/agentic-27b"))
        self.assertEqual(manifest["resource_request"]["physical_gpu_indices"], [2, 3, 4])
        self.assertEqual(manifest["resource_request"]["docker_slots"], 0)

    def test_exact_mini_swe_bash_schema(self):
        source = (ROOT / "benchmarks/vendor/mini-swe-agent/src/minisweagent/models/utils/actions_toolcall.py").read_text()
        tree = ast.parse(source)
        binding = next(node for node in tree.body if isinstance(node, ast.Assign) and
                       any(isinstance(target, ast.Name) and target.id == "BASH_TOOL"
                           for target in node.targets))
        self.assertEqual(ast.literal_eval(binding.value), probe.request_plan()["tools"][0])

    def test_drift_and_review_block_server(self):
        manifest = json.loads(probe.MANIFEST.read_text())
        changed = json.loads(json.dumps(manifest))
        changed["resource_request"]["ports"] = [8000]
        with self.assertRaisesRegex(RuntimeError, "manifest drift"):
            probe.validate(changed)
        with patch.dict(probe.SOURCE_PINS, {"models/agentic-27b/chat_template.jinja": "0" * 64}):
            with self.assertRaisesRegex(RuntimeError, "Source drift"):
                probe.validate(manifest)
        with patch.object(probe.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "Independent auto bash review gate"):
                probe.execute(manifest)
            popen.assert_not_called()

    def test_complete_call_requires_raw_and_parser_agreement(self):
        raw = "</think><tool_call>\n<function=bash>\n<parameter=command>pwd</parameter>\n</function>\n</tool_call>"
        evidence = probe.assess(self.response(raw))
        self.assertEqual(evidence["finish_reason"], "stop")
        self.assertIn("</tool_call>", evidence["raw_decoded"])
        for response in (self.response(raw, finish="length"),
                         self.response(raw, args='{"command":"ls"}'),
                         self.response("</think><tool_call>\n<function=bash>\n" + " " * 483,
                                       finish="length"),
                         self.response(raw + " extra")):
            with self.assertRaisesRegex(RuntimeError, "did not close cleanly"):
                probe.assess(response)

    def test_missing_ids_fail(self):
        response = self.response("<tool_call><function=bash><parameter=command>pwd</parameter></function></tool_call>")
        response["choices"][0]["token_ids"] = None
        with self.assertRaisesRegex(RuntimeError, "Raw completion IDs"):
            probe.assess(response)

    def test_archived_channel3_whitespace_fails(self):
        archived = json.loads((ROOT / "openscience_workstation_lab/experiments/AGENTICFP8CHANNEL3/tool_response.json").read_text())
        self.assertEqual(archived["choices"][0]["finish_reason"], "length")
        with self.assertRaisesRegex(RuntimeError, "did not close cleanly"):
            probe.assess(archived)


if __name__ == "__main__":
    unittest.main()
