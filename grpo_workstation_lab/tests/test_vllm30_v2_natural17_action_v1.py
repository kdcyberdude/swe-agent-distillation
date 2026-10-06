"""CPU fault checks for NATURAL17 full first-action capture."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
sys.path.insert(0, str(LAB / "orchestration"))
from vllm30_v2_natural17_actor_v1 import frozen_requests, join, require_complete_action
import vllm30_v2_natural17_actor_v1 as actor
from vllm30_v2_natural17_monitor_v1 import create_receipt


def action_response(reason="tool_calls"):
    return {"choices": [{"message": {"tool_calls": [{"function": {
        "name": "bash", "arguments": '{"command":"pwd"}'}}]},
        "finish_reason": reason}]}


class CompleteAction(unittest.TestCase):
    def test_terminal_receipt_private_under_production_umask(self):
        monitor_source = (LAB / "orchestration/vllm30_v2_natural17_monitor_v1.py").read_text()
        self.assertIn('create_receipt(self.receipts / "actor_launch_terminal.json",', monitor_source)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "actor_launch_terminal.json"
            old = os.umask(0o002)
            try:
                create_receipt(path, {"returncode": 0, "stderr": "invocation ID: " + "a" * 32})
            finally:
                os.umask(old)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            with self.assertRaises(FileExistsError):
                create_receipt(path, {"returncode": 1})
    def test_frozen_request_keeps_archived_1024_and_prompt(self):
        _, request, ids = frozen_requests()
        self.assertEqual(request["max_tokens"], 1024)
        self.assertEqual(len(ids), 1302)
        self.assertEqual(request["temperature"], 1)
        self.assertEqual(request["top_p"], 1)
        self.assertEqual(request["seed"], 202609281751)

    def test_completion_rejects_length_and_non_action(self):
        result = {"http_finish_reason": "tool_calls", "finish_reason": "stop"}
        require_complete_action(result, action_response())
        with self.assertRaisesRegex(ValueError, "complete single bash"):
            require_complete_action({**result, "finish_reason": "length"}, action_response())
        with self.assertRaisesRegex(ValueError, "complete single bash"):
            require_complete_action(result, action_response("length"))
        bad = action_response()
        bad["choices"][0]["message"]["tool_calls"][0]["function"]["name"] = "other"
        with self.assertRaisesRegex(ValueError, "complete single bash"):
            require_complete_action(result, bad)

    def test_completion_rejects_invalid_arguments(self):
        result = {"http_finish_reason": "tool_calls", "finish_reason": "stop"}
        padded = action_response()
        padded["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = '{"command":" pwd "}'
        require_complete_action(result, padded)
        for arguments in ("{bad", "{}", '{"command":""}',
                          '{"command":"   "}', '{"command":"\\t\\n"}',
                          '[{"command":"pwd"}]', '{"command":42}'):
            with self.subTest(arguments=arguments):
                bad = action_response()
                bad["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = arguments
                with self.assertRaises(ValueError):
                    require_complete_action(result, bad)

    def test_join_orders_all_steps_and_binds_final(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "capture").mkdir()
            for position in (1, 0):
                (out / "capture" / f"worker-p-{position}.json").write_text(json.dumps({
                    "position": position, "sampled_token_id": 10 + position,
                    "prompt_sha256": actor.PROMPT_SHA, "pid": 42}))
            (out / "capture" / "terminal-p-2.json").write_text('{"pid":42}')
            seen = []
            def fake_bind(**kwargs):
                seen.extend(row["position"] for row in kwargs["steps"])
                return {"http_finish_reason": "tool_calls", "finish_reason": "stop"}
            with patch.object(actor, "OUT", out), patch.object(actor, "bind_captured_completion", side_effect=fake_bind):
                row = join({}, action_response(), 200)
            self.assertEqual(seen, [0, 1])
            self.assertEqual(len(row["worker_files"]), 2)
            self.assertEqual(len(row["worker_sha256"]), 2)

    def test_join_rejects_gap_duplicate_and_over_cap(self):
        for positions in ((0, 2), (0, 0)):
            with self.subTest(positions=positions), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                (out / "capture").mkdir()
                for i, position in enumerate(positions):
                    (out / "capture" / f"worker-p-{i}.json").write_text(json.dumps({
                        "position": position, "prompt_sha256": actor.PROMPT_SHA, "pid": 42}))
                (out / "capture" / "terminal-p-2.json").write_text('{"pid":42}')
                with patch.object(actor, "OUT", out), self.assertRaisesRegex(ValueError, "positions"):
                    join({}, action_response(), 200)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "capture").mkdir()
            for i in range(1025):
                (out / "capture" / f"worker-p-{i}.json").touch()
            (out / "capture" / "terminal-p-2.json").touch()
            with patch.object(actor, "OUT", out), self.assertRaisesRegex(ValueError, "bounded"):
                join({}, action_response(), 200)


if __name__ == "__main__":
    unittest.main()
