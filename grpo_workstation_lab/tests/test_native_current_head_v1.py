"""Independent head math, source separation and ordinary commit regressions."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import torch
import native_current_head_capture_v1 as head
import native_current_head_verify_v1 as verify


def fixture(prediction=1):
    sampler = NS(_grpo_current_head_requests={"native-test": {"prompt_token_count": 2, "prompt_sha256": "prompt-sha"}},
        req_states=NS(total_len=NS(gpu=torch.tensor([2])), prompt_len=NS(gpu=torch.tensor([2]))),
        trace_replay_state=None, logprobs_mode="raw_logprobs", needs_logits_processing=[False],
        penalties_state=NS(use_penalty=[False]))
    batch = NS(req_ids=["native-test"], idx_mapping_np=[0], num_draft_tokens=0,
        positions=torch.tensor([prediction]), logits_indices=torch.tensor([0]))
    class Output:
        num_sampled = torch.tensor([1])
        num_rejected = torch.tensor([0])
        sampled_token_ids = torch.tensor([[2]])
        @property
        def logprobs_tensors(self):
            raise AssertionError("Behavior sampler logprobs must never supply CURRENT")
    return sampler, batch, Output()


class CurrentHeadChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=head.source.LAB / "experiments", prefix="CPU-CURRENT-HEAD-")
        self.artifact = Path(self.temp.name)
        (self.artifact / "capture").mkdir()
        self.manifest = {"current_head_capture": {"policy_checkpoint": "exact-root-policy"}}
        (self.artifact / "manifest.json").write_text(json.dumps(self.manifest))
        self.patches = [patch.object(head, "_artifact", self.artifact), patch.object(head, "_manifest", self.manifest),
            patch.dict(os.environ, {"INVOCATION_ID": "CPU-fixture"})]
        for active in self.patches:
            active.start()
        self.written = []
    def tearDown(self):
        for active in reversed(self.patches):
            active.stop()
        self.temp.cleanup()
        self.assertFalse(torch.cuda.is_initialized())
    def write(self, kind, native, position, row):
        name = f"{kind}-{position}.json"
        (self.artifact / "capture" / name).write_text(json.dumps(row))
        self.written.append((kind, copy.deepcopy(row)))
        return name

    def test_independent_full_vocab_FP32_head_matches_analytic_probability(self):
        logits = torch.tensor([1000., 1001., 1002.], requires_grad=True)
        actual = head.independent_logprob(logits, 2)
        expected = -math.log(math.exp(-2) + math.exp(-1) + 1)
        self.assertAlmostEqual(actual, expected, places=4)
        self.assertIsNone(logits.grad)
        with self.assertRaisesRegex(ValueError, "actual token"):
            head.independent_logprob(logits, 3)

    def test_sampler_score_never_read_and_actual_commit_joined(self):
        sampler, batch, output = fixture()
        logits = torch.tensor([[0., 1., 2.]])
        before = logits.clone()
        with patch.object(head.ordinary, "_write", side_effect=self.write):
            returned = head.observe_native_call(lambda *_: output, sampler, logits, batch)
            self.assertIs(returned, output)
            self.assertTrue(torch.equal(logits, before))
            current = self.written[0][1]
            self.assertAlmostEqual(current["current_native_logprob"], -math.log(1+math.exp(-1)+math.exp(-2)), places=6)
            self.assertFalse(current["sampler_logprobs_read_as_current"])
            self.assertEqual(current["raw_logits_sha256_before"], current["raw_logits_sha256_after"])
            states = NS(total_len=NS(gpu=torch.tensor([3])), prompt_len=NS(np=[2]),
                all_token_ids=NS(gpu=torch.tensor([[1, 2, 2]])))
            runner = NS(sampler=sampler, req_states=states)
            async_output = NS(num_sampled_tokens_np=torch.tensor([1]), sampled_token_ids=torch.tensor([[2]]))
            with patch.object(head, "_original_postprocess", return_value=None):
                head.capture_postprocess(runner, batch, async_output, None)
            self.assertEqual(len(self.written), 2)
            self.assertEqual(self.written[1][1]["selected_token_id"], 2)
            self.assertFalse(sampler._grpo_current_head_pending)

    def test_partial_prefill_and_internal_warmup_emit_no_current_action(self):
        sampler, batch, output = fixture(prediction=0)
        output.num_sampled = torch.tensor([0])
        with patch.object(head.ordinary, "_write", side_effect=self.write):
            self.assertIs(head.observe_native_call(lambda *_: output, sampler, torch.ones(1, 3), batch), output)
            self.assertFalse(self.written)
            sampler._grpo_current_head_requests = {}
            batch.req_ids = ["_warmup_0_"]
            self.assertIs(head.observe_native_call(lambda *_: output, sampler, torch.ones(1, 3), batch), output)
            self.assertFalse(self.written)

    def test_logit_mutation_trace_and_uncommitted_token_are_rejected(self):
        sampler, batch, output = fixture()
        def mutate(_sampler, logits, _batch):
            logits.add_(1)
            return output
        with self.assertRaisesRegex(ValueError, "raw logits changed"):
            head.observe_native_call(mutate, sampler, torch.ones(1, 3), batch)
        sampler.trace_replay_state = object()
        with self.assertRaisesRegex(ValueError, "ordinary one-logit"):
            head.observe_native_call(lambda *_: output, sampler, torch.ones(1, 3), batch)
        sampler.trace_replay_state = None
        with patch.object(head.ordinary, "_write", side_effect=self.write):
            head.observe_native_call(lambda *_: output, sampler, torch.ones(1, 3), batch)
            runner = NS(sampler=sampler, req_states=NS(total_len=NS(gpu=torch.tensor([3])),
                prompt_len=NS(np=[2]), all_token_ids=NS(gpu=torch.tensor([[1, 2, 1]]))))
            async_output = NS(num_sampled_tokens_np=torch.tensor([1]), sampled_token_ids=torch.tensor([[2]]))
            with patch.object(head, "_original_postprocess", return_value=None):
                with self.assertRaisesRegex(ValueError, "not actually committed"):
                    head.capture_postprocess(runner, batch, async_output, None)

    def test_verifier_uses_distinct_current_values_and_rejects_missing_or_copied_density(self):
        case = {"prompt": [1, 2], "generated": [2], "server_scores": [-99.]}
        sampler, batch, output = fixture()
        sampler._grpo_current_head_requests["native-test"]["prompt_sha256"] = hashlib.sha256(b"[1,2]").hexdigest()
        with patch.object(head.ordinary, "_write", side_effect=self.write):
            head.observe_native_call(lambda *_: output, sampler, torch.tensor([[0., 1., 2.]]), batch)
        raw = self.written[0][1]
        commit = {**raw, "kind": "actual_committed_independent_current_head"}
        behavior = {"position": 0, "sampled_token_id": 2, "native_request_id": "native-test",
            "prompt_sha256": raw["prompt_sha256"], "sampling_logprob": -99.}
        self.assertEqual(verify.verify_density_rows(case, [behavior], [raw], [commit]), [raw["current_native_logprob"]])
        self.assertNotEqual(raw["current_native_logprob"], case["server_scores"][0])
        changed = {**raw, "sampler_logprobs_read_as_current": True}
        with self.assertRaisesRegex(ValueError, "Independent current head"):
            verify.verify_density_rows(case, [behavior], [changed], [commit])
        with self.assertRaisesRegex(ValueError, "Every original head action"):
            verify.verify_density_rows(case, [behavior], [], [commit])

    def test_receipt_filename_index_is_shared_and_position_ordered(self):
        for position in [1, 0]:
            (self.artifact / "capture" / f"current-head-raw-9-abc-{position}.json").write_text("{}")
        (self.artifact / "capture" / "terminal-8-abc-2.json").write_text(json.dumps({"request_id": "external"}))
        verify.receipt_index.cache_clear()
        first = verify.receipt_index(str(self.artifact), "immutable-manifest", "immutable-invocation")
        second = verify.receipt_index(str(self.artifact), "immutable-manifest", "immutable-invocation")
        self.assertIs(first, second)
        self.assertEqual([i for i, _ in first[0][("current-head-raw", 9, "abc")]], [0, 1])
        verify.receipt_index.cache_clear()

    def test_full_original_chat_and_all3PP_base_receipt_join_and_exact_policy_identifier(self):
        case = {"prompt": [1, 2], "generated": [2], "server_scores": [-99.], "action_positions": [2]}
        sampler, batch, output = fixture()
        prompt_sha = hashlib.sha256(b"[1,2]").hexdigest()
        sampler._grpo_current_head_requests["native-test"]["prompt_sha256"] = prompt_sha
        with patch.object(head.ordinary, "_write", side_effect=self.write):
            head.observe_native_call(lambda *_: output, sampler, torch.tensor([[0., 1., 2.]]), batch)
        raw = self.written[0][1]
        native, external, pid = "native-test", "chatcmpl-CPU-fixture", os.getpid()
        digest = hashlib.sha256(native.encode()).hexdigest()
        controls = {"temperature": 1, "top_p": 1, "top_k": 0, "min_p": 0,
            "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1}
        body = {"model": head.source.MODEL, "stream": False, "n": 1, "logprobs": True, "top_logprobs": 0,
            "return_token_ids": True, "return_tokens_as_token_ids": True, **controls}
        response = {"id": external, "model": head.source.MODEL, "prompt_token_ids": [1, 2],
            "choices": [{"index": 0, "token_ids": [2], "finish_reason": "stop", "stop_reason": None,
                "logprobs": {"content": [{"token": "token_id:2", "logprob": -99.}]}}],
            "usage": {"completion_tokens": 1}}
        behavior = {"kind": "worker_step", "pid": pid, "native_request_id": native, "request_id": native,
            "position": 0, "sampled_token_id": 2, "raw_model_logprob": -99., "sampling_logprob": -99.,
            "density_basis": "neutral_raw_equals_sampling", "prompt_sha256": prompt_sha,
            "prompt_token_count": 2, "requested": controls, "effective": {"temperature": 1, "top_p": 1, "top_k": 3}}
        owner = {"invocation_id": "CPU-fixture", "unit": "grpo-lab-cpu-current-head.service"}
        for name in ("resident", "imports"):
            (self.artifact / name).mkdir()
        def put(path, value):
            path.write_text(json.dumps(value))
            return {"path": str(path), "sha256": head.source.sha(path)}
        put(self.artifact / "parent_owned_v1.json", owner)
        config = put(self.artifact / "server_config.json", {"CPU_fixture": True})
        pins = {str(path.relative_to(head.source.ROOT)): head.source.sha(path) for path in (
            Path(head.__file__).resolve(), Path(head.ordinary.__file__).resolve(),
            head.source.ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/sample/sampler.py")}
        manifest = {"current_head_capture": {"policy_checkpoint": "exact-root-policy",
            "base_checkpoint_sha256": head.BASE_SHA, "density_basis": head.BASIS, "single_update_only": True},
            "source_sha256": pins}
        put(self.artifact / "manifest.json", manifest)
        manifest_sha = head.source.sha(self.artifact / "manifest.json")
        put(self.artifact / "parent_admission_v1.json", {"manifest_sha256": manifest_sha})
        raw["actor_manifest_sha256"] = manifest_sha
        raw_path = self.artifact / "capture" / f"current-head-raw-{pid}-{digest[:24]}-0.json"
        put(raw_path, raw)
        commit = {**raw, "raw_current_receipt": raw_path.name, "raw_current_receipt_sha256": head.source.sha(raw_path)}
        put(self.artifact / "capture" / f"current-head-worker-{pid}-{digest[:24]}-0.json", commit)
        put(self.artifact / "capture" / f"worker-{pid}-{digest[:24]}-0.json", behavior)
        (self.artifact / "capture" / "current-head-raw-0.json").unlink()
        put(self.artifact / "capture" / f"terminal-{pid}-{digest[:24]}-1.json", {"kind": "native_terminal",
            "request_id": external, "native_request_id": native, "generated_token_ids": [2], "finish_reason": "stop"})
        put(self.artifact / "imports" / f"current-head-{pid}.json", {"pid": pid, "invocation_id": "CPU-fixture",
            "manifest_sha256": manifest_sha, "density_basis": head.BASIS, "source_sha256": pins,
            "policy_unchanged_single_update_required": True, "trace_replay_enabled": False})
        proof_path = head.source.LAB / "reports/root_current_model_full_hash_and_identity_resume_v2.json"
        proof = head.source.load(proof_path)
        identity = proof["current_file_identity"]
        workers = []
        for rank, worker_pid in enumerate([91, 92, pid]):
            common = {"schema_version": 1, "pid": worker_pid, "pp_rank": rank, "policy_version": "base",
                "loaded_lora_adapter_ids": [], "invocation_id": "CPU-fixture", "boot_id": proof["boot_id"]}
            resident = {**common, "selected_tensors": {}, "quant_samples": {}, "checkpoint": {
                "device": identity["device"], "inode": identity["inode"], "size_bytes": identity["size"],
                "mtime_ns": identity["mtime_ns"], "recorded_full_sha256": proof["sha256"]}}
            resident_spec = put(self.artifact / "resident" / f"resident-pp{rank}-{worker_pid}.json", resident)
            pre = {**common, "event": "zero_adapter_request_registered", "native_request_id": native,
                "lora_request": None, "prompt_sha256": prompt_sha, "prompt_token_count": 2,
                "resident_receipt_sha256": resident_spec["sha256"], "time_ns": 1}
            pre_spec = put(self.artifact / "resident" / f"request-pp{rank}-{worker_pid}-{digest}.json", pre)
            post = {**common, "event": "selected_base_unchanged_after_native_finish", "native_request_id": native,
                "resident_receipt_sha256": resident_spec["sha256"], "request_receipt_sha256": pre_spec["sha256"],
                "selected_base_identity_unchanged": True, "selected_tensors": {}, "quant_samples": {}, "time_ns": 2}
            put(self.artifact / "resident" / f"post-request-pp{rank}-{worker_pid}-{digest}.json", post)
            workers.append({"pp_rank": rank, "pid": worker_pid, "resident_path": resident_spec["path"],
                "resident_sha256": resident_spec["sha256"]})
        service = {"artifact_root": str(self.artifact), "owner_path": str(self.artifact / "parent_owned_v1.json"),
            "original_service_owner": owner, "unit": owner["unit"], "base_url": "http://127.0.0.1:9999/v1",
            "server_config_sha256": config["sha256"], "workers": workers, "native_capture_required": True}
        binding = {"schema_version": 1, "root_authorized_once": True, "acting": service, "summary": service,
            "policy": {"version": "base", "alias": head.source.MODEL, "checkpoint": "exact-root-policy"},
            "current_checkpoint_full_hash_and_identity": {"path": str(proof_path), "sha256": head.source.sha(proof_path)}}
        request_bytes, response_bytes = json.dumps(body), json.dumps(response)
        http = {"http_status": 200, "endpoint": service["base_url"] + "/chat/completions",
            "request_body_utf8": request_bytes, "response_body_utf8": response_bytes,
            "request_body_sha256": hashlib.sha256(request_bytes.encode()).hexdigest(),
            "response_body_sha256": hashlib.sha256(response_bytes.encode()).hexdigest()}
        http_spec = put(self.artifact / "actual_HTTP.json", http)
        verify.receipt_index.cache_clear()
        result = verify.verify_call(binding, case, http_spec)
        self.assertEqual(result["current_native_logprobs"], [raw["current_native_logprob"]])
        self.assertFalse(result["strict_current_native_vs_behavior"]["strict_selected_actions_pass"])
        self.assertEqual(len(result["all3PP_base_zero_LoRA_receipts"]), 3)
        binding["policy"]["checkpoint"] = "wrong-root-policy"
        with self.assertRaisesRegex(ValueError, "adapter-byte witness"):
            verify.verify_call(binding, case, http_spec)
        verify.receipt_index.cache_clear()


if __name__ == "__main__":
    unittest.main()
