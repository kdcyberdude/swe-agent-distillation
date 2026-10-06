"""CPU-only checks for the heldout validation candidate."""

import json
import tempfile
import unittest
from pathlib import Path

import resum_bf16_validation_candidate as candidate


class ValidationCandidateTest(unittest.TestCase):
    def test_server_flag_comparison(self):
        base = ["vllm", "serve", "model", "--port", "8010", "--max-model-len", "32768"]
        adapter = base[:]
        adapter[4] = "8011"
        adapter += ["--enable-lora", "--max-lora-rank", "32",
                    "--lora-modules", "policy=/adapter"]
        self.assertEqual(candidate.common_server_argv(base),
                         candidate.common_server_argv(adapter))
        adapter[6] = "8192"
        self.assertNotEqual(candidate.common_server_argv(base),
                            candidate.common_server_argv(adapter))

    def test_audit_requires_all_pairs_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            server_bytes = b'{"server": "fixture"}'
            server_sha = candidate.hashlib.sha256(server_bytes).hexdigest()
            checkpoint = "a" * 64
            revision = "base-revision"
            grader = "grader-image"
            jobs = []
            tasks = json.loads((candidate.ROOT / "benchmarks/resum_task_splits.json").read_text())["validation"]
            for task in tasks:
                for seed in candidate.SEEDS:
                    for arm in ("base", "adapter"):
                        run_dir = root / arm / task["instance_id"] / f"seed_{seed}"
                        run_dir.mkdir(parents=True)
                        alias = "policy" if arm == "adapter" else candidate.MODEL
                        version = "validation-adapter" if arm == "adapter" else "base"
                        summary_count = (1 if seed == 46 else
                                         int(task == tasks[0] and arm == "adapter"))
                        result = {
                            "status": "complete", "instance_id": task["instance_id"],
                            "model": candidate.MODEL, "harness": "mini-swe-agent",
                            "context_window": 32768, "history_mode": "summary",
                            "max_output_tokens_per_call": 8192, "max_steps": 60,
                            "tool_timeout_seconds": 300, "capture_training_data": True,
                            "server_config_sha256": server_sha,
                            "sampling": {"temperature": 1.0, "top_p": 1.0, "seed": seed},
                            "compaction_threshold": 24576, "summary_max_tokens": 2048,
                            "policy_base": candidate.MODEL, "model_revision": revision,
                            "served_model_alias": alias, "policy_version": version,
                            "policy_checkpoint": checkpoint if arm == "adapter" else revision,
                            "summary_model_alias": candidate.MODEL,
                            "verification": {"resolved": arm == "adapter"},
                            "grader_version": "v1", "grader_image_id": grader,
                            "model_calls": 1,
                            "usage": {"llm_calls_with_usage": 1, "prompt_tokens": 101,
                                      "completion_tokens": 23},
                            "context_management": {"summary_count": summary_count,
                                                   "summary_input_tokens": 50 * summary_count,
                                                   "summary_output_tokens": 10 * summary_count},
                            "elapsed_seconds": 12.5,
                        }
                        (run_dir / "result.json").write_text(json.dumps(result))
                        (run_dir / "server_config.json").write_bytes(server_bytes)
                        (run_dir / "context_requests.jsonl").write_text("{}\n")
                        (run_dir / "context_events.jsonl").write_text(
                            json.dumps({"event": "compaction"}) + "\n" if summary_count else "")
                        call = {"training_eligible": True, "policy_precision": "bf16",
                                "policy_base": candidate.MODEL,
                                "served_model": alias, "policy_version": version,
                                "checkpoint_id": checkpoint if arm == "adapter" else revision}
                        (run_dir / "training_calls.jsonl").write_text(json.dumps(call) + "\n")
                        jobs.append({"arm": arm, "task_number": task["task_number"],
                                     "instance_id": task["instance_id"], "seed": seed,
                                     "run_dir": str(run_dir)})
            manifest = {
                "split_sha256": candidate.digest(candidate.ROOT / "benchmarks/resum_task_splits.json"),
                "task_index_sha256": candidate.digest(candidate.ROOT / "benchmarks/task_ids.json"),
                "source_sha256": {name: candidate.digest(candidate.ROOT / name)
                                  for name in candidate.SOURCES},
                "server_config_sha256": {"base": server_sha, "adapter": server_sha},
                "adapter_alias": "policy", "adapter_checkpoint_id": checkpoint,
                "jobs": jobs,
            }
            report = candidate.audit(manifest)
            self.assertEqual(report["counts"]["adapter_only"], 24)
            self.assertEqual(len(report["pairs"]), 24)
            self.assertEqual(report["compaction_strata"]["both_compacted"]["pairs"], 12)
            self.assertEqual(report["compaction_strata"]["mixed_compaction"]["pairs"], 1)
            self.assertEqual(report["compaction_strata"]["neither_compacted"]["pairs"], 11)
            first_task = min(tasks, key=lambda task: task["task_number"])
            self.assertEqual(report["pairs"][0]["task_number"], first_task["task_number"])
            self.assertEqual(report["pairs"][0]["instance_id"], first_task["instance_id"])
            self.assertEqual(report["pairs"][0]["base"]["agent_prompt_tokens"], 101)
            self.assertEqual(report["pairs"][0]["adapter"]["summary_input_tokens"], 50)
            self.assertEqual(report["pairs"][0]["adapter"]["wall_seconds"], 12.5)
            with self.assertRaisesRegex(ValueError, "24 complete paired"):
                candidate.audit({**manifest, "jobs": jobs[:-1]})
            bad = root / "adapter" / jobs[1]["instance_id"] / f"seed_{jobs[1]['seed']}" / "training_calls.jsonl"
            (bad).write_text(json.dumps({"policy_precision": "quantized"}) + "\n")
            with self.assertRaisesRegex(ValueError, "call provenance"):
                candidate.audit(manifest)
            (bad).write_text(json.dumps(call) + "\n")
            result_path = bad.parent / "result.json"
            result = json.loads(result_path.read_text())
            del result["usage"]["prompt_tokens"]
            result_path.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "invalid agent_prompt_tokens"):
                candidate.audit(manifest)


if __name__ == "__main__":
    unittest.main()
