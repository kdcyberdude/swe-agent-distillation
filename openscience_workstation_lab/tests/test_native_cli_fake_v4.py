import http.server
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from unittest.mock import patch


LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "tests"))
import native_cli_fake_v4 as probe  # noqa: E402


class NativeFakeTests(unittest.TestCase):
    def test_prepare_keeps_state_and_workspace_disposable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "new"
            receipt = probe.prepare(root)
            self.assertEqual(json.loads((root / "workspace/fixture-input.json").read_text()),
                             {"a": 6, "b": 7})
            config = json.loads((root / "private/config/openscience.json").read_text())
            self.assertEqual(config["model"], "local/fake-native-v4")
            self.assertEqual(config["provider"]["local"]["options"]["baseURL"],
                             "http://127.0.0.1:9000/v1")
            self.assertEqual(config["permission"]["bash"], "allow")
            self.assertEqual(config["permission"]["webfetch"], "deny")
            self.assertEqual(receipt["config_sha256"], probe.sha256(
                root / "private/config/openscience.json"))
            for part in ("config", "data", "cache", "state", "relay"):
                self.assertTrue((root / "private" / part).is_dir())
            with self.assertRaises(FileExistsError):
                probe.prepare(root)

    def test_container_command_is_isolated_and_capped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv = probe.build_container_command(root, root / "private/relay")
            for item in ("--network=none", "--cap-drop=ALL", "--memory=8g",
                         "--memory-swap=8g", "--pids-limit=128",
                         "--security-opt=no-new-privileges"):
                self.assertIn(item, argv)
            self.assertIn("type=bind,src=" + str(probe.RUNTIME)
                          + ",dst=/opt/openscience/openscience,readonly", argv)
            self.assertNotIn("/var/run/docker.sock", " ".join(argv))
            self.assertIn("OPENSCIENCE_DISABLE_PROJECT_CONFIG=1", argv)

    def test_fake_provider_offers_bash_then_final(self):
        probe.FakeProvider.seen = []
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), probe.FakeProvider)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
            payload = {"model": probe.MODEL, "stream": False, "messages": [
                {"role": "user", "content": "calculate"}], "tools": [
                {"type": "function", "function": {"name": "bash"}}]}
            def call(value):
                req = urllib.request.Request(url, data=json.dumps(value).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=3) as response:
                    return json.load(response)
            first = call(payload)
            tool = first["choices"][0]["message"]["tool_calls"][0]
            self.assertEqual(tool["function"]["name"], "bash")
            self.assertIn("fixture-result.json", json.loads(tool["function"]["arguments"])["command"])
            payload["messages"].append({"role": "tool", "content": "42"})
            second = call(payload)
            self.assertEqual(second["choices"][0]["message"]["content"],
                             "Native fake diagnostic completed.")
            self.assertEqual([item["emitted_tool"] for item in probe.FakeProvider.seen],
                             [True, False])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cleanup_on_native_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "episode"
            cid = "a" * 64
            calls = []
            mounts = [{"Source": str(root / name), "Target": target, "ReadOnly": False}
                      for name, target in (("workspace", "/workspace"),
                                           ("private", "/agent_home"))]
            mounts += [{"Source": str(root / "private/relay"), "Target": "/bridge_socket",
                        "ReadOnly": True}, {"Source": str(probe.RELAY_PATH),
                        "Target": "/bridge/relay.py", "ReadOnly": True},
                       {"Source": str(probe.RUNTIME), "Target": "/opt/openscience/openscience",
                        "ReadOnly": True}]
            inspect = {"NetworkMode": "none", "Mounts": mounts, "CapDrop": ["ALL"],
                       "SecurityOpt": ["no-new-privileges"], "Memory": 8 * 1024**3,
                       "MemorySwap": 8 * 1024**3, "NanoCpus": 2_000_000_000,
                       "PidsLimit": 128}

            def checked(argv, **_kwargs):
                calls.append(argv)
                if argv[:2] == ["docker", "run"]:
                    return cid
                if argv[:2] == ["docker", "inspect"]:
                    return json.dumps(inspect)
                return ""

            def native(argv, **_kwargs):
                if "-c" in argv:
                    return subprocess.CompletedProcess(argv, 0, "", "")
                return subprocess.CompletedProcess(argv, 1, "", "fake native failure")

            with patch.object(probe, "source_gate"), patch.object(
                    probe, "checked", side_effect=checked), patch.object(
                    probe.subprocess, "run", side_effect=native):
                with self.assertRaises(SystemExit):
                    probe.run(root)
            receipt = json.loads((root / "receipt.json").read_text())
            self.assertEqual(receipt["status"], "fail")
            self.assertTrue(receipt["cleanup"]["container_removed"])
            self.assertTrue(receipt["cleanup"]["host_relay_stopped"])
            self.assertTrue(receipt["cleanup"]["fake_server_stopped"])
            self.assertIn(["docker", "rm", "-f", cid], calls)


if __name__ == "__main__":
    unittest.main()
