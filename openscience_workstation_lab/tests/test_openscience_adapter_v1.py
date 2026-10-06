import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "adapters/run_one_openscience_v1.py"
spec = importlib.util.spec_from_file_location("openscience_adapter_v1", SOURCE)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class FakeHarness:
    IMAGE = "test-image"
    def __init__(self):
        self.stopped = False
        self.verified = False

    def start_workspace(self, task, out):
        workspace = out / "workspace"
        workspace.mkdir()
        return workspace

    def command(self, *args, **kwargs):
        return type("Result", (), {"stdout": "snapshot-head\n"})()

    def start_telemetry_proxy(self, upstream, out, metadata):
        return object(), "http://127.0.0.1:9000"

    def stop_telemetry_proxy(self, process):
        self.stopped = True

    def docker_args(self, workspace, network):
        assert network == "none"
        return ["--network=none", "--mount", f"type=bind,src={workspace},dst=/workspace"]

    def cli_prompt(self, task):
        return task["problem_statement"]

    def collect_patch(self, workspace):
        return "diff --git a/x b/x\n"

    def verify(self, task, patch, out):
        self.verified = True
        assert task["test_patch"] == "SECRET TEST"
        return {"resolved": True}


class FakeTransport:
    network_mode = "none"
    container_model_url = "http://127.0.0.1:9000/v1"
    def __init__(self, fail=False):
        self.closed = False
        self.fail = fail
        self.kwargs = None

    def run(self, **kwargs):
        self.kwargs = kwargs
        if self.fail:
            raise RuntimeError("fake agent failure")
        (kwargs["output_dir"] / "events.jsonl").write_text(
            json.dumps({"type": "done", "status": "completed", "exitCode": 0,
                        "children": [], "tokens": {"input": 1, "output": 2}}) + "\n")
        return {"exit_code": 0}

    def close(self):
        self.closed = True


class AdapterTests(unittest.TestCase):
    def test_frozen_cohort_and_local_url(self):
        self.assertEqual(adapter.frozen_task("rich_3471")["instance_id"], "rich_3471")
        with self.assertRaises(ValueError):
            adapter.frozen_task("rich_4075")
        for url in ("https://127.0.0.1:8000/v1", "http://example.com:8000/v1",
                    "http://127.0.0.1:8000/v1?x=1"):
            with self.assertRaises(ValueError):
                adapter.checked_local_url(url)

    def test_config_denies_remote_tools_and_scrubs_environment(self):
        plan = {"model": "gemma-local", "context": 4096, "max_output": 1024, "steps": 4,
                "deadline": 30}
        config = adapter.config_for(plan, "http://127.0.0.1:9000/v1")
        self.assertEqual(config["provider"]["local"]["options"]["baseURL"],
                         "http://127.0.0.1:9000/v1")
        self.assertTrue(all(config["permission"][name] == "deny" for name in adapter.DENIED))
        self.assertEqual(config["permission"]["*"], "deny")
        self.assertNotIn("OPENAI_API_KEY", adapter.isolated_env())
        self.assertIn("--delegation", adapter.cli_argv(plan, "fix issue"))

    def test_injected_episode_uses_existing_verifier_after_agent_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "episode"
            plan = {"output_dir": str(out), "model_endpoint": "http://127.0.0.1:8000/v1",
                    "instance_id": "rich_3471", "model": "gemma-local",
                    "server_config_sha256": "0" * 64, "context": 4096,
                    "max_output": 1024, "steps": 4, "deadline": 30}
            task = {"problem_statement": "Fix issue", "test_patch": "SECRET TEST"}
            harness = FakeHarness()
            transport = FakeTransport()
            result = adapter.run_with_qualified_transport(plan, task, transport, harness)
            self.assertEqual(result["status"], "complete")
            self.assertTrue(harness.verified and harness.stopped and transport.closed)
            self.assertNotIn("SECRET TEST", repr(transport.kwargs))
            self.assertIn("--network=none", transport.kwargs["docker_args"])
            self.assertTrue((out / "agent.patch").exists())
            self.assertTrue((out / "private/config/openscience.json").exists())

    def test_failure_closes_agent_and_telemetry(self):
        with tempfile.TemporaryDirectory() as directory:
            harness = FakeHarness()
            transport = FakeTransport(fail=True)
            result = adapter.run_with_qualified_transport(
                {"output_dir": str(Path(directory) / "episode"),
                 "model_endpoint": "http://127.0.0.1:8000/v1", "instance_id": "rich_3471",
                 "model": "gemma-local", "server_config_sha256": "0" * 64,
                 "context": 4096, "max_output": 1024, "steps": 4, "deadline": 30},
                {"problem_statement": "Fix issue", "test_patch": "SECRET TEST"},
                transport, harness)
            self.assertEqual(result["status"], "error")
            self.assertTrue(transport.closed and harness.stopped)
            self.assertFalse(harness.verified)


if __name__ == "__main__":
    unittest.main()
