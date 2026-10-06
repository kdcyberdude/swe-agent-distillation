"""CPU-only checks for group planning and exact capture admission."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import group_rollout as rollout


class RolloutValidationTest(unittest.TestCase):
    def test_train_membership_and_distinct_commands(self):
        self.assertEqual(rollout.train_number("rich_3067"), 104)
        args = argparse.Namespace(task="rich_3067", group_dir=Path("/tmp/group"),
                                  seed_base=101, base_url="http://127.0.0.1:8000/v1",
                                  context=65536, output_cap=32768, max_steps=60,
                                  tool_timeout_seconds=120, server_config=Path("/tmp/server.json"))
        commands = [rollout.command(args, i) for i in range(6)]
        self.assertEqual(len({line[line.index("--seed") + 1] for line in commands}), 6)
        self.assertEqual(len({line[line.index("--output-dir") + 1] for line in commands}), 6)
        self.assertTrue(all("--capture-training-data" in line for line in commands))
        self.assertTrue(all("mini-swe-agent" in line for line in commands))

    def test_rejects_mismatched_exact_capture(self):
        task = rollout.task_metadata("rich_3067")
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            (run_dir / "server_config.json").write_text("{}")
            server_sha = rollout.sha256(run_dir / "server_config.json")
            revision = "kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2"
            result = {"status": "complete", "instance_id": task["instance_id"],
                      "model": rollout.MODEL, "policy_base": rollout.MODEL,
                      "policy_version": "base", "harness": "mini-swe-agent",
                      "history_mode": "summary", "context_window": 65536,
                      "max_output_tokens_per_call": 32768, "max_steps": 60,
                      "tool_timeout_seconds": 120, "capture_training_data": True,
                      "base_commit": task["base_commit"], "snapshot_head": task["base_commit"],
                      "server_config_sha256": server_sha,
                      "sampling": {"temperature": 1.0, "top_p": 1.0, "seed": 101},
                      "model_revision": revision, "policy_checkpoint": revision,
                      "served_model_alias": rollout.MODEL,
                      "summary_model_alias": rollout.MODEL,
                      "grader_version": "test", "grader_image_id": "sha256:test",
                      "verification": {"resolved": False}, "model_calls": 1,
                      "rollout_id": "test/one", "started_at": "start", "finished_at": "finish"}
            (run_dir / "result.json").write_text(json.dumps(result))
            request = {"request_kind": "agent", "segment_index": 0,
                       "rollout_id": "test/one", "input_token_ids": [1, 2], "input_tokens": 2}
            (run_dir / "context_requests.jsonl").write_text(json.dumps(request) + "\n")
            call = {"task_id": task["instance_id"], "segment_index": 0,
                    "request_kind": "agent", "policy_version": "base",
                    "policy_base": rollout.MODEL, "policy_precision": "quantized",
                    "served_model": rollout.MODEL, "checkpoint_id": revision,
                    "training_eligible": True, "rollout_id": "test/one",
                    "prompt_token_ids": [1, 2], "completion_token_ids": [3],
                    "selected_logprobs": [-0.5], "sampling": {"top_k": 0},
                    "response": {"prompt_token_ids": [1, 2], "choices": [{
                        "logprobs": {"content": [{"token": "token_id:3", "logprob": -0.5}]}}]}}
            calls = run_dir / "training_calls.jsonl"
            calls.write_text(json.dumps(call) + "\n")
            args = argparse.Namespace(context=65536, input_cap=32768,
                                      output_cap=32768, max_steps=60, tool_timeout_seconds=120)
            with patch.object(rollout, "sha256", side_effect=lambda path: server_sha if path.name == "server_config.json" else "snapshot"):
                accepted = rollout.validate_episode(run_dir, task=task, seed=101, args=args,
                                                    snapshot_sha="snapshot", expected_head=task["base_commit"],
                                                    server_sha=server_sha)
                self.assertFalse(accepted["resolved"])
                call["response"]["choices"][0]["logprobs"]["content"][0]["token"] = "token_id:4"
                calls.write_text(json.dumps(call) + "\n")
                with self.assertRaisesRegex(ValueError, "exact response capture mismatch"):
                    rollout.validate_episode(run_dir, task=task, seed=101, args=args,
                                             snapshot_sha="snapshot", expected_head=task["base_commit"],
                                             server_sha=server_sha)

    def test_prepared_snapshot_head_is_distinct_from_task_base(self):
        task = rollout.task_metadata("rich_3067")
        archive = rollout.ROOT / "data/snapshots/rich_3067.tgz"
        self.assertEqual(rollout.snapshot_head(archive),
                         "fbef5921fbabe35504c24c79a0e2206dadeb0bf8")
        self.assertNotEqual(rollout.snapshot_head(archive), task["base_commit"])


if __name__ == "__main__":
    unittest.main()
