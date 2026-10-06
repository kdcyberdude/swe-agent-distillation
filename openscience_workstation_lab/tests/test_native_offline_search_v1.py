import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import native_offline_search_v1 as probe
from test_native_cli_fake_v11 import valid_inspect


class OfflineSearchTests(unittest.TestCase):
    def test_private_helper_and_combined_envelope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "episode"
            receipt = probe.prepare(root)
            self.assertEqual(probe.prior.sha256(root / "private/data/bin/rg"), probe.helper.HELPER_SHA)
            self.assertEqual(receipt["offline_helper"]["sha256"], probe.helper.HELPER_SHA)
            config = json.loads((root / "private/config/openscience.json").read_text())
            self.assertEqual(config["provider"]["local"]["models"][probe.prior.MODEL]["limit"],
                             {"context": 32768, "output": 2048})
            with self.assertRaises(FileExistsError):
                probe.helper.stage(root / "private")

    def test_source_drift_precedes_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rg"
            source.write_bytes(b"wrong")
            with patch.object(probe.helper, "HELPER", source):
                with self.assertRaisesRegex(RuntimeError, "drift"):
                    probe.helper.stage(Path(directory) / "private")

    def test_actor_uid_and_actual_mounts(self):
        root = Path("/tmp/offline-search")
        value = valid_inspect(root)
        value["Config"]["User"] = f"{os.getuid()}:{os.getgid()}"
        probe.inspect(value, root)
        value["Config"]["User"] = "0:0"
        with self.assertRaisesRegex(RuntimeError, "UID"):
            probe.inspect(value, root)

    def test_actual_provider_offers_three_tools_and_accepts_results(self):
        server = object.__new__(probe.SearchProvider)
        server.path = "/v1/chat/completions"
        server.seen = []
        replies = []
        server.reply = replies.append
        body = {"model": probe.prior.MODEL, "tools": [
            {"function": {"name": name}} for name in ("grep", "glob", "bash")], "messages": []}
        for messages in ([], [{"role": "tool", "content": "offline_search_sentinel"}]):
            body["messages"] = messages
            raw = json.dumps(body).encode()
            server.headers = {"Content-Length": str(len(raw))}
            server.rfile = io.BytesIO(raw)
            server.do_POST()
        calls = replies[0]["choices"][0]["message"]["tool_calls"]
        self.assertEqual([x["function"]["name"] for x in calls], ["grep", "glob", "bash"])
        self.assertNotIn("tool_calls", replies[1]["choices"][0]["message"])
        self.assertEqual(server.seen[1]["tool_results"], body["messages"])

    def test_tool_error_or_wrong_result_cannot_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            events = [{"type": "tool_use", "part": {"tool": name, "state": {
                "status": "completed", "output": output}}} for name, output in
                (("bash", "42"), ("grep", "offline_search_sentinel"), ("glob", "fixture-search.txt"))]
            path.write_text("\n".join(json.dumps(x) for x in events))
            probe.require_search(path)
            events[1]["part"]["state"]["status"] = "error"
            path.write_text("\n".join(json.dumps(x) for x in events))
            with self.assertRaisesRegex(RuntimeError, "grep"):
                probe.require_search(path)


if __name__ == "__main__":
    unittest.main()
