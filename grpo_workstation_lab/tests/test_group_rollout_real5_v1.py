"""CPU-only fake runner/service/Docker tests for prospective real #5 collection."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import group_rollout_real5_v1 as real


class Clock:
    def __init__(self):
        self.value = 0
    def __call__(self):
        return self.value


class ControllerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = self.root / "server.json"
        self.config.write_text(json.dumps({"argv": ["vllm", "serve", "--port", "8021",
            "--served-model-name", real.prior.MODEL, "--enable-lora", "--max-lora-rank", "32",
            "--logprobs-mode", "raw_logprobs"]}))
        self.clock = Clock()
        self.binding = {"observed_live": True, "config_sha256": real.prior.sha256(self.config),
                        "port": 8021, "adapter_request": None, "unit": "serve.service",
                        "invocation_id": "inv-1", "main_pid": 100, "main_start_ticks": 1000,
                        "cgroup": "/serve", "worker_uuid": "worker-1", "worker_pid": 101,
                        "worker_start_ticks": 1001, "endpoint_owner_pid": 100}
        self.calls = []
        def runner(argv, run_dir, timeout, env):
            self.calls.append((argv, run_dir, timeout, env))
            self.clock.value += 1
            return 0
        self.runner = runner
        self.docker = lambda _: True
        self.cleanup_calls = []
        def cleanup(run_dir):
            self.cleanup_calls.append(run_dir)
            return {"reconciled": True, "owned_before": [], "stopped": [], "removed": [], "owned_after": []}
        self.cleanup = cleanup
        self.service = lambda: dict(self.binding)
        self.validate = lambda run_dir, **kw: {"status": "complete", "rollout_id": run_dir.name,
                                                "grader_version": "g1", "grader_image_id": "image1"}
        self.patches = [patch.object(real.prior, "train_number", return_value=5),
                        patch.object(real.prior, "task_metadata", return_value={"instance_id": real.TASK,
                                                                                "base_commit": "a" * 40}),
                        patch.object(real.prior, "snapshot_head", return_value="b" * 40),
                        patch.object(real.prior, "sha256", side_effect=lambda p: __import__("hashlib").sha256(Path(p).read_bytes()).hexdigest()
                                     if Path(p).exists() else "c" * 64)]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def collect(self, **overrides):
        kwargs = {"group_dir": self.root / "group", "base_url": "http://127.0.0.1:8021/v1",
                  "server_config": self.config, "service_witness": self.service,
                  "docker_witness": self.docker, "docker_cleanup": self.cleanup,
                  "runner": self.runner,
                  "validate": self.validate, "monotonic": self.clock}
        kwargs.update(overrides)
        return real.collect(**kwargs)

    def test_six_fresh_seeds_exact_env_and_persistent_receipt(self):
        report = self.collect()
        self.assertEqual(report["status"], "complete")
        self.assertEqual([a["seed"] for a in report["attempts"]], list(real.SEEDS))
        self.assertEqual(len({a["run_dir"] for a in report["attempts"]}), 6)
        self.assertEqual(len(self.calls), 6)
        self.assertEqual(len(self.cleanup_calls), 6)
        for argv, _, timeout, env in self.calls:
            self.assertEqual(timeout, 900)
            self.assertEqual(env["GRPO_LAB_BOUNDED_DOCKER"], "1")
            self.assertEqual(env["GRPO_LAB_EXACT_CONTEXT"], "1")
            self.assertIn("--capture-training-data", argv)
        saved = json.loads((self.root / "group/group_real5_v1.json").read_text())
        self.assertEqual(saved["status"], "complete")
        self.assertEqual(saved["attempts"][0]["service_before"], saved["attempts"][0]["service_after"])

    def test_no_witness_fails_before_directory_or_runner(self):
        with self.assertRaisesRegex(ValueError, "external live"):
            self.collect(service_witness=None)
        self.assertFalse((self.root / "group").exists())
        self.assertFalse(self.calls)

    def test_no_cleanup_fails_before_directory_or_runner(self):
        with self.assertRaisesRegex(ValueError, "cleanup required"):
            self.collect(docker_cleanup=None)
        self.assertFalse((self.root / "group").exists())
        self.assertFalse(self.calls)

    def test_service_drift_stops_before_next_attempt(self):
        count = 0
        def service():
            nonlocal count
            count += 1
            result = dict(self.binding)
            if count == 2:
                result["worker_start_ticks"] += 1
            return result
        report = self.collect(service_witness=service)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(report["attempts"]), 1)
        self.assertIn("live service changed", report["attempts"][0]["error"])

    def test_orphan_and_capture_failure_stop_without_retry(self):
        seen = 0
        def docker(_):
            nonlocal seen
            seen += 1
            return seen == 1
        report = self.collect(docker_witness=docker)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(report["attempts"][0]["owned_docker_reconciled"])
        self.assertEqual(len(self.cleanup_calls), 1)
        self.assertEqual(json.loads((self.root / "group/group_real5_v1.json").read_text())["status"], "incomplete")

    def test_bad_capture_stops_after_one_attempt_with_post_service_receipt(self):
        def bad_capture(run_dir, **kw):
            raise ValueError("missing selected score")
        report = self.collect(validate=bad_capture)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(report["attempts"]), 1)
        self.assertEqual(report["attempts"][0]["service_after"],
                         report["attempts"][0]["service_before"])
        self.assertIn("missing selected score", report["attempts"][0]["error"])

    def test_episode_timeout_is_checked_even_if_runner_claims_success(self):
        def late(argv, run_dir, timeout, env):
            self.calls.append((argv, run_dir, timeout, env))
            self.clock.value += 901
            return 0
        report = self.collect(runner=late)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(len(self.calls), 1)
        self.assertIn("attempt deadline", report["attempts"][0]["error"])

    def test_deadline_stops_group_and_saves_incomplete(self):
        def slow(argv, run_dir, timeout, env):
            self.calls.append((argv, run_dir, timeout, env))
            self.clock.value += 6001
            return 0
        report = self.collect(runner=slow)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(len(self.calls), 1)
        self.assertIn("deadline", report["attempts"][0]["error"])

    def test_runner_failure_reconciles_and_stops_without_retry(self):
        def failed(argv, run_dir, timeout, env):
            self.calls.append((argv, run_dir, timeout, env))
            return 7
        report = self.collect(runner=failed)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(self.cleanup_calls), 1)
        self.assertEqual(report["attempts"][0]["docker_cleanup"]["owned_after"], [])
        self.assertIn("runner exit 7", report["attempts"][0]["error"])

    def test_cleanup_failure_is_saved_and_stops_without_retry(self):
        def failed_cleanup(run_dir):
            raise RuntimeError("Docker unavailable")
        report = self.collect(docker_cleanup=failed_cleanup)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(len(self.calls), 1)
        self.assertIn("Docker unavailable", report["attempts"][0]["docker_cleanup_error"])


if __name__ == "__main__":
    unittest.main()
