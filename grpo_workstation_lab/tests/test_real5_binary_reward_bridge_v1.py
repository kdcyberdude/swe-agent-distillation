"""CPU fixtures for the read-only real #5 Boolean reward join."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import group_rollout_real5_v1 as controller
import real5_binary_reward_bridge_v1 as bridge


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.group_dir = Path(self.temp.name) / "group"
        self.group_dir.mkdir()
        self.server = Path(self.temp.name) / "server.json"
        self.server.write_text("{}")
        self.selection = json.loads(bridge.SELECTION.read_text())["primary"]
        self.group_path = self.group_dir / "group_real5_v1.json"
        self.results = []
        self.manifest = {
            "schema_version": 1, "status": "complete", "task_number": 5,
            "task": {"instance_id": controller.TASK, "base_commit": "a" * 40},
            "seeds": list(controller.SEEDS), "retry_limit": 0,
            "snapshot_sha256": "s" * 64, "snapshot_head": "b" * 40,
            "server_config_sha256": controller.prior.sha256(self.server),
            "selection_sha256": controller.prior.sha256(bridge.SELECTION),
            "episode_timeout_seconds": controller.EPISODE_SECONDS,
            "group_wall_seconds_max": controller.GROUP_SECONDS,
            "attempts": []}
        for i, seed in enumerate(controller.SEEDS):
            run = self.group_dir / f"attempt_{i:02d}_seed_{seed}"
            run.mkdir()
            result = {
                "status": "complete", "instance_id": controller.TASK,
                "rollout_id": f"rollout-{i}", "snapshot_head": "b" * 40,
                "policy_version": "base", "policy_checkpoint": "checkpoint-a",
                "model_revision": "checkpoint-a", "grader_version": "grader-v1",
                "grader_image_id": "image-a", "started_at": f"start-{i}",
                "finished_at": f"end-{i}", "model_calls": 2 if i == 0 else 1,
                "verification": {"resolved": i in (0, 1),
                                 "failure_stage": None if i in (0, 1) else "pytest",
                                 "pytest_exit_code": 0 if i in (0, 1) else 1}}
            self.results.append(result)
            (run / "result.json").write_text(json.dumps(result))
            calls, requests = [], []
            for j in range(result["model_calls"]):
                prompt = [10 + j, 11 + j]
                completion = [20 + j] * (j + 1)
                common = {"task_id": controller.TASK, "rollout_id": result["rollout_id"],
                          "segment_index": j, "policy_version": "base",
                          "policy_base": controller.prior.MODEL,
                          "policy_precision": "quantized", "checkpoint_id": "checkpoint-a"}
                requests.append({**common, "request_kind": "agent",
                                 "input_token_ids": prompt, "temperature": 1, "top_p": 1})
                calls.append({**common, "prompt_token_ids": prompt,
                              "completion_token_ids": completion,
                              "sampling": {"top_k": 0},
                              "selected_logprobs": [-0.2] * len(completion)})
            (run / "training_calls.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in calls))
            (run / "context_requests.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in requests))
            (run / "trajectory.json").write_text(json.dumps({"messages": [
                {"role": "system", "content": "test"}, {"role": "user", "content": "task"}]}))
            args = self._args()
            command = controller.prior.command(args, i)
            binding = {"unit": "test.service", "invocation_id": "inv-1",
                       "main_pid": 9, "main_start_ticks": 99, "cgroup": "/test",
                       "worker_uuid": "worker-1", "worker_pid": 10,
                       "worker_start_ticks": 100, "endpoint_owner_pid": 9,
                       "config_sha256": self.manifest["server_config_sha256"],
                       "port": 8021, "adapter_request": None}
            self.manifest["attempts"].append({
                "attempt_index": i, "seed": seed, "status": "complete",
                "run_dir": str(run), "command": command,
                "docker_cleanup": {"reconciled": True, "owned_after": []},
                "service_before": binding, "service_after": binding,
                "rollout_id": result["rollout_id"], "model_revision": result["model_revision"],
                "snapshot_head": result["snapshot_head"],
                "grader_version": result["grader_version"],
                "grader_image_id": result["grader_image_id"],
                "resolved": result["verification"]["resolved"],
                "calls": result["model_calls"], "started_at": result["started_at"],
                "finished_at": result["finished_at"]})
        self.save()

    def _args(self):
        from argparse import Namespace
        return Namespace(task=controller.TASK, group_dir=self.group_dir,
                         seed_base=controller.SEEDS[0], base_url="http://127.0.0.1:8021/v1",
                         server_config=self.server,
                         context=self.selection["combined_tokens_per_call"],
                         input_cap=self.selection["input_tokens_per_call"],
                         output_cap=self.selection["output_tokens_per_call"],
                         max_steps=self.selection["max_steps_per_attempt"],
                         tool_timeout_seconds=self.selection["tool_timeout_seconds"])

    def save(self):
        self.group_path.write_text(json.dumps(self.manifest))

    @staticmethod
    def fake_validate(run_dir, **_):
        result = json.loads((run_dir / "result.json").read_text())
        return {"status": result["status"], "rollout_id": result["rollout_id"],
                "model_revision": result["model_revision"],
                "snapshot_head": result["snapshot_head"],
                "grader_version": result["grader_version"],
                "grader_image_id": result["grader_image_id"],
                "resolved": result["verification"]["resolved"],
                "calls": result["model_calls"], "started_at": result["started_at"],
                "finished_at": result["finished_at"]}

    def score(self):
        return bridge._score_complete_group(
            self.group_path, validate_episode=self.fake_validate,
            segments_from_capture=bridge.prepared.segments_from_capture)

    def test_mixed_group_joins_real_masks_and_binary_outcomes(self):
        scored = self.score()
        self.assertEqual([row["reward"] for row in scored["attempts"]], [1, 1, 0, 0, 0, 0])
        self.assertEqual(scored["reward_population_std"], (2 / 9) ** 0.5)
        self.assertEqual([s["weight"] for s in scored["attempts"][0]["segments"]],
                         [1 / 18, 2 / 18])
        self.assertEqual([s["action_count"] for s in scored["segment_receipts"]["rollout-0"]],
                         [1, 2])
        self.assertTrue(all(len(s["segment_sha256"]) == 64 for s in
                            scored["segment_receipts"]["rollout-0"]))
        self.assertEqual(len(scored["source_hashes"]), 27)
        self.assertTrue(scored["update_allowed"])
        self.assertFalse(scored["learner_update_admitted"])

    def test_zero_variance_records_skip(self):
        for i, result in enumerate(self.results):
            result["verification"] = {"resolved": False, "failure_stage": "pytest",
                                      "pytest_exit_code": 1}
            run = self.group_dir / f"attempt_{i:02d}_seed_{controller.SEEDS[i]}"
            (run / "result.json").write_text(json.dumps(result))
            self.manifest["attempts"][i]["resolved"] = False
        self.save()
        scored = self.score()
        self.assertTrue(scored["zero_variance"])
        self.assertFalse(scored["update_allowed"])
        self.assertEqual(scored["next_action"], "skip_optimizer_scheduler_policy_version")
        self.assertEqual([row["advantage"] for row in scored["attempts"]], [0] * 6)

    def test_incomplete_or_reordered_group_rejected(self):
        self.manifest["attempts"][0]["status"] = "invalid"
        self.save()
        with self.assertRaisesRegex(ValueError, "missing, reordered, or incomplete"):
            self.score()
        self.manifest["attempts"][0]["status"] = "complete"
        self.manifest["attempts"][0]["seed"] += 1
        self.save()
        with self.assertRaisesRegex(ValueError, "missing, reordered, or incomplete"):
            self.score()

    def test_checkpoint_drift_rejected_by_binary_group_contract(self):
        self.results[-1]["model_revision"] = "checkpoint-b"
        self.results[-1]["policy_checkpoint"] = "checkpoint-b"
        run = self.group_dir / f"attempt_05_seed_{controller.SEEDS[-1]}"
        (run / "result.json").write_text(json.dumps(self.results[-1]))
        for name in ("training_calls.jsonl", "context_requests.jsonl"):
            path = run / name
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                row["checkpoint_id"] = "checkpoint-b"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.manifest["attempts"][-1]["model_revision"] = "checkpoint-b"
        self.save()
        with self.assertRaisesRegex(ValueError, "drift"):
            self.score()

    def test_ambiguous_verifier_failure_rejected(self):
        self.results[0]["verification"] = {"resolved": False,
                                            "failure_stage": "test_patch_apply",
                                            "pytest_exit_code": None}
        run = self.group_dir / f"attempt_00_seed_{controller.SEEDS[0]}"
        (run / "result.json").write_text(json.dumps(self.results[0]))
        self.manifest["attempts"][0]["resolved"] = False
        self.save()
        with self.assertRaisesRegex(ValueError, "incomplete or may be infrastructure"):
            self.score()

    def test_capture_mask_mismatch_rejected(self):
        run = self.group_dir / f"attempt_00_seed_{controller.SEEDS[0]}"
        calls = (run / "training_calls.jsonl").read_text().splitlines()
        call = json.loads(calls[0])
        call["selected_logprobs"] = []
        calls[0] = json.dumps(call)
        (run / "training_calls.jsonl").write_text("\n".join(calls) + "\n")
        with self.assertRaises(ValueError):
            self.score()

    def test_nonfinite_selected_score_rejected(self):
        run = self.group_dir / f"attempt_00_seed_{controller.SEEDS[0]}"
        path = run / "training_calls.jsonl"
        calls = [json.loads(line) for line in path.read_text().splitlines()]
        calls[0]["selected_logprobs"] = [float("nan")]
        path.write_text("".join(json.dumps(call) + "\n" for call in calls))
        with self.assertRaisesRegex(ValueError, "mask/logprob"):
            self.score()

    def test_cleanup_or_service_drift_rejected(self):
        self.manifest["attempts"][2]["docker_cleanup"]["reconciled"] = False
        self.save()
        with self.assertRaisesRegex(ValueError, "cleanup or service"):
            self.score()
        self.manifest["attempts"][2]["docker_cleanup"]["reconciled"] = True
        self.manifest["attempts"][2]["service_before"]["worker_pid"] = 11
        self.save()
        with self.assertRaisesRegex(ValueError, "service witness changed"):
            self.score()


if __name__ == "__main__":
    unittest.main()
