"""Focused role, cap, policy reuse and frozen-summary transport checks."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "grpo_workstation_lab/adapters"), str(ROOT / "grpo_workstation_lab/orchestration")]
import fresh_grounded_K6_common_v1 as common
import fresh_grounded_K6_capture_runner_v1 as runner
import launch_fresh_grounded_K6_parent_v1 as parent


def fixture_binding():
    acting = {"artifact_root": str(common.LAB / "experiments/CPUFIXTUREACTOR"),
        "owner_path": str(common.LAB / "experiments/CPUFIXTUREACTOR/parent_owned_v1.json"),
        "unit": "grpo-lab-cpufixtureactor.service", "base_url": "http://127.0.0.1:8032/v1",
        "server_config_sha256": "0" * 64, "native_capture_required": True,
        "workers": [{"pp_rank": rank, "pid": rank + 100, "start_ticks": 1} for rank in range(3)]}
    summary = {"artifact_root": str(common.LAB / "experiments/CPUFIXTURESUMMARY"),
        "owner_path": str(common.LAB / "experiments/CPUFIXTURESUMMARY/parent_owned_v1.json"),
        "unit": "grpo-lab-cpufixturesummary.service", "base_url": "http://127.0.0.1:8031/v1",
        "server_config_sha256": "0" * 64}
    return {"schema_version": 1, "root_authorized_once": True, "acting": acting, "summary": summary,
        "policy": {"version": "base", "alias": common.MODEL,
                   "checkpoint": "kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2"}}


def native_fixture(directory):
    """CPU-only v5 schema fixture, including real sampler V2 validation."""
    root = Path(directory)
    (root / "capture").mkdir()
    (root / "resident").mkdir()
    binding = fixture_binding()
    service = binding["acting"]
    service.update(artifact_root=str(root), owner_path=str(root / "parent_owned_v1.json"),
                   original_service_owner={"invocation_id": "CPU-fixture-only"})
    def write(path, value):
        path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
        return common.sha(path)
    write(Path(service["owner_path"]), service["original_service_owner"])
    native = "CPU-native-only"
    digest = hashlib.sha256(native.encode()).hexdigest()
    prompt = [1, 2, 3]
    prompt_sha = hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
    body = {"model": common.MODEL, "stream": False, "n": 1, "logprobs": True, "top_logprobs": 0,
        "return_token_ids": True, "return_tokens_as_token_ids": True, "max_tokens": 2,
        "temperature": 1, "top_p": 1, "top_k": 0, "min_p": 0,
        "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1}
    scores = [-0.2, -0.3]
    response = {"id": "CPU-http-only", "model": common.MODEL, "prompt_token_ids": prompt,
        "choices": [{"index": 0, "finish_reason": "length", "stop_reason": None, "token_ids": [7, 8],
            "logprobs": {"content": [{"token": "token_id:%d" % token, "logprob": score}
                                     for token, score in zip((7, 8), scores)]}}],
        "usage": {"completion_tokens": 2}}
    write(root / "capture/terminal-fixture.json", {"kind": "native_terminal", "request_id": response["id"],
        "native_request_id": native, "generated_token_ids": [7, 8], "finish_reason": "length", "stop_reason": None})
    for index, (token, score) in enumerate(zip((7, 8), scores)):
        write(root / "capture" / ("worker-102-%s-%d.json" % (digest[:24], index)),
            {"pid": 102, "request_id": native, "native_request_id": native, "position": index,
             "sampled_token_id": token, "raw_model_logprob": score, "sampling_logprob": score,
             "prompt_sha256": prompt_sha, "prompt_token_count": len(prompt), "requested": body})
    for worker in service["workers"]:
        rank, pid = worker["pp_rank"], worker["pid"]
        path = root / "resident" / ("resident-pp%d-%d.json" % (rank, pid))
        resident = {"schema_version": 1, "pid": pid, "pp_rank": rank, "boot_id": "CPU-boot-only",
            "invocation_id": "CPU-fixture-only", "policy_version": "base", "loaded_lora_adapter_ids": [],
            "selected_tensors": [{"sha256": "CPU-selected-bytes-only"}], "quant_samples": {"packed": [1]}}
        worker.update(resident_path=str(path), resident_sha256=write(path, resident))
        metadata = {**resident, "native_request_id": native, "resident_receipt_sha256": worker["resident_sha256"]}
        pre = root / "resident" / ("request-pp%d-%d-%s.json" % (rank, pid, digest))
        write(pre, {**metadata, "event": "zero_adapter_request_registered", "lora_request": None,
                    "prompt_sha256": prompt_sha, "prompt_token_count": len(prompt), "time_ns": 1})
        post = root / "resident" / ("post-request-pp%d-%d-%s.json" % (rank, pid, digest))
        write(post, {**metadata, "event": "selected_base_unchanged_after_native_finish",
                    "request_receipt_sha256": common.sha(pre), "selected_base_identity_unchanged": True,
                    "time_ns": 2})
    return binding, body, response


class FreshCollectorTest(unittest.TestCase):
    def setUp(self):
        import resum_context
        for module, name in ((runner.frozen.capture1, "capture_request"),
            (runner.frozen.capture1, "runpy"), (runner.frozen.capture2, "install_http_capture"),
            (runner.frozen.capture2, "EXPECTED_SERVICE_URL"),
            (runner.frozen.capture3, "install_competition_context"), (resum_context, "ContextManager")):
            self.addCleanup(setattr, module, name, getattr(module, name))

    def test_base_join_accepts_v5_without_adapter_fields_and_rejects_density_or_base_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            binding, body, response = native_fixture(directory)
            result = common.native_join(binding, body, response)
            self.assertEqual([link["pp_rank"] for link in result["all_pp"]], [0, 1, 2])
            self.assertEqual(result["native"]["generated_token_ids"], [7, 8])
            changed = copy.deepcopy(response)
            changed["choices"][0]["logprobs"]["content"][0]["logprob"] = -2
            with self.assertRaisesRegex(ValueError, "score differs"):
                common.native_join(binding, body, changed)
            post = Path(result["all_pp"][1]["after_path"])
            value = common.load(post)
            value["selected_tensors"][0]["sha256"] = "different"
            post.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "selected-base"):
                common.native_join(binding, body, response)

    def test_installed_grounded_context_projects_source_once(self):
        import summary_fidelity_API_projection_v1 as projection
        class FakeCompetition:
            def __init__(self, **kwargs):
                pass
            def _summarize_incremental(self, full, entries, *, source_begin, source_end):
                raise AssertionError("CPU fixture must not send a summary request")
        with patch.object(runner, "_original_context", return_value=FakeCompetition):
            runner.install_capture(fixture_binding())
            context = runner.frozen.capture3.install_competition_context()
        manager = context()
        full = [{"role": "system"}, {"role": "user"}, {"role": "tool", "extra": "raw only"}]
        with patch.object(projection, "projected_incremental", return_value="projected") as projected:
            self.assertEqual(manager._summarize_incremental(full, full[2:], source_begin=2, source_end=3), "projected")
        self.assertEqual(projected.call_count, 1)
        self.assertEqual(projected.call_args.args[1:], (manager, full, full[2:]))
        self.assertEqual(manager.grounded_memory_max_tokens, 8192)
        self.assertEqual(manager.safety_margin, 256)

    def test_complete_case_mapping_interoperates_with_sealed_training_helper(self):
        import fresh_grounded_K6_group_entry_v1 as collector
        import resum_grpo_training_v1 as learner
        episodes, cases = [], []
        for index in range(6):
            episode = {"rollout_index": index, "seed": index + 100, "rollout_id": "CPU-fixture-%d" % index,
                "resolved": index == 2, "reward": int(index == 2), "all_agent_calls": 1, "all_agent_actions": 2,
                "grader_version": "CPU-fixture-only", "grader_image_id": "CPU-fixture-only"}
            call = {"prompt_token_ids": [1, 2, 3], "completion_token_ids": [4, 5], "selected_logprobs": [-2.1, -3.2]}
            case = collector.agent_case({"attempt_index": index, "seed": episode["seed"]},
                episode, 0, {"input_ids": [1, 2, 3, 4, 5], "resum_segment_index": 0}, call, {})
            case["segment_index"] = index
            episodes.append(episode)
            cases.append(case)
        group = {"synthetic": False, "partition": "train", "validation_only": False, "planned_rollouts": 6,
            "instance_id": "rich_4070", "policy_version": "base", "checkpoint_id": "CPU-fixture-only",
            "total_raw_agent_calls": 6, "total_raw_agent_actions": 12, "episodes": episodes, "all_agent_cases": cases}
        # This is a CPU schema fixture, never admitted as actual captured work.
        records = learner.records_from_binding(group, "a" * 64)
        self.assertEqual(len(records), 6)
        self.assertEqual(records[2]["reward"], 1)
        self.assertEqual(records[0]["segments"][0]["action_mask"], [False, False, False, True, True])
        self.assertEqual(records[0]["segments"][0]["old_logprobs"], [None, None, None, -2.1, -3.2])

    def test_prespecified_six_current_train_seeds_and_combined_caps(self):
        binding = fixture_binding()
        original = copy.deepcopy(binding)
        args = argparse.Namespace(id="CPUFIXTUREK6", iteration=1, task="rich_4070", seed_base=2026100400,
                                  parallel_attempts=2, episode_seconds=1800)
        manifest = parent.build(args, binding)
        self.assertEqual(binding, original)
        self.assertEqual(manifest["task_number"], 19)
        self.assertTrue(manifest["legacy_development_exposure_preserved"])
        self.assertEqual([row["seed"] for row in manifest["episodes"]], list(range(2026100400, 2026100406)))
        self.assertEqual(manifest["resource_request"]["host_ram_peak_gib_estimate"], 20)
        self.assertEqual(manifest["resource_request"]["docker_slots"], 2)
        for row in manifest["episodes"]:
            argv = row["argv"]
            self.assertEqual(argv[argv.index("--max-steps") + 1], "60")
            self.assertEqual(argv[argv.index("--context") + 1], "32768")
            self.assertEqual(argv[argv.index("--summary-max-tokens") + 1], "2048")
            self.assertNotIn("--force", argv)
            self.assertNotIn("--force-resume", argv)
        self.assertEqual(manifest["rendered_memory_max_tokens"], 8192)
        self.assertFalse(manifest["optimizer_admission"])

    def test_validation_task_and_non_native_acting_worker_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "TRAIN"):
            common.train_task("fastapi_14349")
        binding = fixture_binding()
        binding["acting"]["native_capture_required"] = False
        with self.assertRaisesRegex(ValueError, "three native"):
            common.validate_binding(binding)

    def test_current_updated_alias_is_reused_and_summary_routes_to_frozen_base(self):
        binding = fixture_binding()
        binding["policy"] = {"version": "training-iteration-2", "alias": "current-trained-iteration-2",
                             "checkpoint": "a" * 64}
        common.validate_binding(binding)
        runner.install_capture(binding)
        request, kind = runner.frozen.capture1.capture_request({"model": "hosted_vllm/current-trained-iteration-2",
                                                               "logprobs": True, "api_base": "agent-proxy"})
        self.assertEqual((kind, request["api_base"]), ("agent", "agent-proxy"))
        request, kind = runner.frozen.capture1.capture_request({"model": "hosted_vllm/" + common.MODEL,
            "temperature": 1, "top_p": 1, "api_base": "agent-proxy",
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}})
        self.assertEqual((kind, request["api_base"]), ("frozen_compactor", "http://127.0.0.1:8031/v1"))
        with self.assertRaisesRegex(ValueError, "Frozen base"):
            runner.frozen.capture1.capture_request({"model": "hosted_vllm/current-trained-iteration-2",
                "temperature": 1, "top_p": 1,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}})


if __name__ == "__main__":
    unittest.main()
