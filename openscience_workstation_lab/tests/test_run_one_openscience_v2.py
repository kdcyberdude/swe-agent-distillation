import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ADAPTERS = Path(__file__).resolve().parents[1] / "adapters"
sys.path.insert(0, str(ADAPTERS))
import run_one_openscience_v2 as adapter  # noqa: E402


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

    def bootstrap(self, container_id, repo, log_path, *, created_at):
        self.calls.append("bootstrap")

    def start_workspace(self, task, out):
        workspace = out / "workspace"
        workspace.mkdir()
        return workspace

    def cli_prompt(self, task):
        return task["problem_statement"]

    def collect_patch(self, workspace):
        self.calls.append("collect")
        return "diff --git a/x b/x\n"

    def verify(self, task, patch, out):
        self.calls.append("verify")
        return {"resolved": False}

    def stop_telemetry_proxy(self, process):
        self.calls.append("telemetry_stop")

    def summarize_telemetry(self, path):
        return {}


class FakeTransport:
    container_model_url = "http://127.0.0.1:9000/v1"

    def __init__(self, fail=False):
        self.fail = fail
        self.closed = False
        self.task = None

    def run(self, **kwargs):
        self.task = kwargs["task"]
        if self.fail:
            raise TimeoutError("fake timeout")
        (kwargs["config_path"].parents[2] / "events.jsonl").write_text(
            json.dumps({"type": "done", "status": "completed", "exitCode": 0,
                        "children": []}) + "\n")
        return {"exit_code": 0, "post_bootstrap_head": "a" * 40}

    def close(self):
        self.closed = True
        return {"container_removed": True}


class TransportTests(unittest.TestCase):
    def test_bootstrap_before_agent_and_network_inspect(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            harness = FakeHarness()
            transport = adapter.DockerTransport(harness, out)
            workspace = out / "workspace"
            workspace.mkdir()
            (out / "private/config").mkdir(parents=True)
            task = {"instance_id": "rich_3471", "repo": "textualize/rich",
                    "created_at": "2025-01-01", "problem_statement": "Fix"}
            def command(argv, **_kwargs):
                if argv[:2] == ["docker", "run"]:
                    return subprocess.CompletedProcess(argv, 0, "a" * 64 + "\n", "")
                if argv[:2] == ["docker", "inspect"]:
                    return subprocess.CompletedProcess(argv, 0, "none\n", "")
                if "rev-parse" in argv:
                    self.assertIn("bootstrap", harness.calls)
                    return subprocess.CompletedProcess(argv, 0, "b" * 40 + "\n", "")
                if "/bridge/relay.py" in argv:
                    harness.calls.append("bridge")
                return subprocess.CompletedProcess(argv, 0, "", "")
            def agent(argv, **_kwargs):
                self.assertEqual(harness.calls, ["bootstrap", "bridge"])
                self.assertIn("--network=none", transport_run_args[0])
                return subprocess.CompletedProcess(argv, 0, "{}\n", "")
            transport_run_args = []
            def capture_command(argv, **kwargs):
                if argv[:2] == ["docker", "run"]:
                    transport_run_args.append(argv)
                return command(argv, **kwargs)
            with patch.object(adapter, "checked_command", side_effect=capture_command), patch.object(
                    adapter.subprocess, "run", side_effect=agent):
                result = transport.run(workspace=workspace, task=task,
                    plan={"deadline": 30, "model": "fake"},
                    config_path=out / "private/config/openscience.json",
                    telemetry_url="http://127.0.0.1:8765", prompt="Fix")
                self.assertEqual(result["post_bootstrap_head"], "b" * 40)
                self.assertEqual(result["inspected_network_mode"], "none")
                transport.close()
                self.assertTrue(transport.cleanup["container_removed"])

    def test_real_transport_timeout_captures_output_and_removes_container(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            harness = FakeHarness()
            transport = adapter.DockerTransport(harness, out)
            workspace = out / "workspace"
            workspace.mkdir()
            (out / "private/config").mkdir(parents=True)
            task = {"instance_id": "rich_3471", "repo": "textualize/rich",
                    "created_at": "2025-01-01"}
            def command(argv, **_kwargs):
                if argv[:2] == ["docker", "run"]:
                    return subprocess.CompletedProcess(argv, 0, "a" * 64 + "\n", "")
                if argv[:2] == ["docker", "inspect"]:
                    return subprocess.CompletedProcess(argv, 0, "none\n", "")
                if "rev-parse" in argv:
                    return subprocess.CompletedProcess(argv, 0, "b" * 40 + "\n", "")
                return subprocess.CompletedProcess(argv, 0, "", "")
            with patch.object(adapter, "checked_command", side_effect=command), patch.object(
                    adapter.subprocess, "run", side_effect=subprocess.TimeoutExpired(
                        cmd="docker exec", timeout=60, output=b"partial\n", stderr=b"timeout\n")):
                with self.assertRaisesRegex(TimeoutError, "outer agent deadline"):
                    transport.run(workspace=workspace, task=task,
                        plan={"deadline": 30, "model": "fake"},
                        config_path=out / "private/config/openscience.json",
                        telemetry_url="http://127.0.0.1:8765", prompt="Fix")
                self.assertEqual((out / "events.jsonl").read_bytes(), b"partial\n")
                self.assertEqual((out / "cli_stderr.log").read_bytes(), b"timeout\n")
                transport.close()
                self.assertTrue(transport.cleanup["container_removed"])

    def test_timeout_closes_and_writes_terminal_result(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "episode"
            config = Path(directory) / "server.json"
            config.write_text("{}")
            plan = {"output_dir": str(out), "model_endpoint": "http://127.0.0.1:8000/v1",
                    "instance_id": "rich_3471", "model": "fake", "context": 4096,
                    "max_output": 1024, "steps": 3, "deadline": 30,
                    "server_config_path": str(config), "server_config_sha256": "0" * 64}
            task = {"instance_id": "rich_3471", "repo": "textualize/rich",
                    "created_at": "2025-01-01", "problem_statement": "Fix",
                    "test_patch": "SECRET TEST"}
            harness = FakeHarness()
            transport = FakeTransport(fail=True)
            with patch.object(adapter, "start_telemetry", return_value=(object(), "http://127.0.0.1:8765")):
                result = adapter.run_episode(plan, task, harness, transport)
            self.assertEqual(result["status"], "error")
            self.assertTrue(transport.closed)
            self.assertNotIn("test_patch", transport.task)
            self.assertIn("telemetry_stop", harness.calls)
            self.assertNotIn("verify", harness.calls)
            self.assertTrue((out / "result.json").exists())


if __name__ == "__main__":
    unittest.main()
