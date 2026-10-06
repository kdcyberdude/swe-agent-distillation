from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ADAPTERS = Path(__file__).resolve().parents[1] / "adapters"
sys.path.insert(0, str(ADAPTERS))
import run_one_openscience_v3 as adapter  # noqa: E402


class FakeHarness:
    IMAGE = "fake-image"

    def __init__(self):
        self.calls = []

    def docker_args(self, workspace, network="none"):
        root = adapter.ROOT
        return ["--rm", "--network=none", "--memory=8g",
                "--mount", f"type=bind,src={workspace},dst=/workspace",
                "--mount", f"type=bind,src={root / 'data/sandbox/setup.py'},dst=/sandbox/setup.py,readonly",
                "--mount", f"type=bind,src={root / 'benchmarks/pin_fastapi.py'},dst=/sandbox/pin_fastapi.py,readonly"]

    def bootstrap(self, *_args, **_kwargs):
        self.calls.append("bootstrap")


class TransportTests(unittest.TestCase):
    def test_bridge_numeric_user_and_readiness_precede_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            workspace = out / "workspace"
            workspace.mkdir()
            (out / "private/config").mkdir(parents=True)
            harness = FakeHarness()
            transport = adapter.DockerTransport(harness, out)
            task = {"instance_id": "rich_3471", "repo": "textualize/rich",
                    "created_at": "2025-01-01"}
            calls = []

            def command(argv, **_kwargs):
                calls.append(argv)
                if argv[:2] == ["docker", "run"]:
                    return subprocess.CompletedProcess(argv, 0, "a" * 64 + "\n", "")
                if argv[:2] == ["docker", "inspect"]:
                    return subprocess.CompletedProcess(argv, 0, "none\n", "")
                if "rev-parse" in argv:
                    self.assertEqual(harness.calls, ["bootstrap"])
                    return subprocess.CompletedProcess(argv, 0, "b" * 40 + "\n", "")
                return subprocess.CompletedProcess(argv, 0, "", "")

            def ready(container_id, *, uid, gid):
                self.assertEqual(container_id, "a" * 64)
                self.assertTrue(any(argv[:3] == ["docker", "exec", "-u"] and
                                    f"{uid}:{gid}" in argv and "/bridge/relay.py" in argv
                                    for argv in calls))
                calls.append(["ready"])
                return {"ready": True, "route": "GET /v1/models"}

            def cli(argv, **_kwargs):
                self.assertEqual(calls[-1], ["ready"])
                return subprocess.CompletedProcess(argv, 0, "{}\n", "")

            with patch.object(adapter.v2, "checked_command", side_effect=command), \
                 patch.object(adapter, "guest_ready", side_effect=ready), \
                 patch.object(adapter.subprocess, "run", side_effect=cli):
                result = transport.run(workspace=workspace, task=task,
                    plan={"deadline": 30, "model": "fake"},
                    config_path=out / "private/config/openscience.json",
                    telemetry_url="http://127.0.0.1:8765", prompt="Fix")
                self.assertTrue(result["bridge_readiness"]["ready"])
                self.assertEqual(result["inspected_network_mode"], "none")
                docker_run = calls[0]
                self.assertIn("--network=none", docker_run)
                self.assertIn("--cap-drop=ALL", docker_run)
                self.assertIn("--memory-swap=8g", docker_run)
                self.assertTrue(any("openscience_socket_relay_v3.py" in value for value in docker_run))
                transport.close()
                self.assertTrue(transport.cleanup["container_removed"])

    def test_guest_readiness_retries_then_returns(self):
        responses = [subprocess.CompletedProcess([], 1, "", "not yet"),
                     subprocess.CompletedProcess([], 0, "", "")]
        with patch.object(adapter.subprocess, "run", side_effect=responses) as call:
            receipt = adapter.guest_ready("a" * 64, uid=1000, gid=1001, timeout=2)
        self.assertEqual(receipt["attempts"], 2)
        self.assertEqual(receipt["guest_bridge_user"], "1000:1001")
        self.assertEqual(call.call_args.args[0][2:5], ["-u", "1000:1001", "a" * 64])


if __name__ == "__main__":
    unittest.main()
