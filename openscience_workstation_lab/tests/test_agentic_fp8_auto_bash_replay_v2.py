"""CPU regressions over saved automatic tool evidence."""

import copy
import json
import sys
import unittest
from pathlib import Path

from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "openscience_workstation_lab/adapters"))
import agentic_fp8_auto_bash_replay_v2 as subject  # noqa: E402


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.request = json.loads((subject.ARTIFACT / "tool_request.json").read_text())
        cls.response = json.loads((subject.ARTIFACT / "tool_response.json").read_text())
        cls.tokenizer = Tokenizer.from_file(str(ROOT / "models/agentic-27b/tokenizer.json"))

    def test_saved_bytes_pass_without_rewriting_old_failure(self):
        before = (subject.ARTIFACT / "probe_result.json").read_bytes()
        result = subject.replay()
        self.assertEqual(result["status"], "auto_tool_protocol_pass")
        self.assertEqual(result["original_wrapper_status"], "failed")
        self.assertEqual(before, (subject.ARTIFACT / "probe_result.json").read_bytes())

    def test_wrong_finish_and_request_choice_fail(self):
        response = copy.deepcopy(self.response)
        response["choices"][0]["finish_reason"] = "stop"
        with self.assertRaises(ValueError):
            subject.validate(self.request, response, self.tokenizer)
        request = copy.deepcopy(self.request)
        request["tool_choice"] = {"type": "function", "function": {"name": "bash"}}
        with self.assertRaises(ValueError):
            subject.validate(request, self.response, self.tokenizer)

    def test_truncated_and_missing_ids_fail(self):
        for ids in (None, self.response["choices"][0]["token_ids"][:-1]):
            response = copy.deepcopy(self.response)
            response["choices"][0]["token_ids"] = ids
            if isinstance(ids, list):
                response["usage"]["completion_tokens"] = len(ids)
            with self.assertRaises(ValueError):
                subject.validate(self.request, response, self.tokenizer)

    def test_parser_disagreement_and_malformed_arguments_fail(self):
        for arguments in ('{"command":"ls"}', '{'):
            response = copy.deepcopy(self.response)
            response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = arguments
            with self.assertRaises(ValueError):
                subject.validate(self.request, response, self.tokenizer)

    def test_archived_whitespace_failure_rejected(self):
        archived = json.loads((ROOT / "openscience_workstation_lab/experiments/AGENTICFP8CHANNEL3/tool_response.json").read_text())
        with self.assertRaises(ValueError):
            subject.validate(self.request, archived, self.tokenizer)


if __name__ == "__main__":
    unittest.main()
