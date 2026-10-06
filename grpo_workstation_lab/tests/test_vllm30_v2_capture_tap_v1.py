"""CPU-only V2 source-shape and commit-boundary tests; no service activation."""
from __future__ import annotations

import os
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from vllm.sampling_params import SamplingParams
from vllm.config.parallel import ParallelConfig
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu.sample.output import SamplerOutput

ADAPTERS = Path(__file__).resolve().parents[1] / "adapters"
sys.path.insert(0, str(ADAPTERS))
from vllm30_v2_capture_patch_v1 import render  # noqa: E402
from vllm30_v2_capture_tap_v1 import (  # noqa: E402
    register, capture_postprocess, native_terminal, bind_captured_completion)


def fixture(*, count=1, sampled=7, score_id=7, score=-0.3, committed=7,
            internal_id="chatcmpl-v2-test"):
    params = SamplingParams(temperature=1, top_p=1, top_k=0, logprobs=1)
    request = NS(req_id=internal_id, prompt_token_ids=[2, 3],
                 sampling_params=params)
    runner = NS(
        is_last_pp_rank=True, speculator=None, num_speculative_steps=0,
        adaptive_verification=None, batch_sharder=None,
        vllm_config=NS(parallel_config=ParallelConfig(),
                       scheduler_config=NS(async_scheduling=False)),
        sampler=NS(logprobs_mode="raw_logprobs", trace_replay_state=None,
                   sampling_states=NS(temperature=NS(np=np.array([1.])),
                                      top_p=NS(np=np.array([1.])),
                                      top_k=NS(np=np.array([100])),
                                      min_p=NS(np=np.array([0.])),
                                      num_logprobs=np.array([1]), vocab_size=100),
                   penalties_state=NS(use_penalty=np.array([False])),
                   needs_logits_processing=np.array([False])),
        req_states=NS(req_id_to_index={request.req_id: 0},
                      prompt_len=NS(np=np.array([2])),
                      total_len=NS(gpu=torch.tensor([3])),
                      all_token_ids=NS(gpu=torch.tensor([[2, 3, committed]]))),
    )
    register(runner, request)
    batch = NS(req_ids=[request.req_id], idx_mapping_np=np.array([0]),
               num_draft_tokens=0, has_structured_output_reqs=False)
    # These are the installed V2 SamplerOutput and LogprobsTensors classes.
    raw = SamplerOutput(
        sampled_token_ids=torch.tensor([[sampled]]),
        logprobs_tensors=LogprobsTensors(
            torch.tensor([[score_id]]), torch.tensor([[score]]),
            torch.tensor([1])), num_nans=None,
        num_sampled=torch.tensor([count]), num_rejected=torch.tensor([0]))
    copied = NS(copy_event=NS(synchronize=lambda: None),
                sampled_token_ids=raw.sampled_token_ids.numpy(),
                num_sampled_tokens_np=raw.num_sampled.numpy(),
                logprobs_tensors=raw.logprobs_tensors)
    return runner, batch, copied


def join_fixture(capture_dir, *, external_id="chatcmpl-v2-test",
                 internal_id="chatcmpl-v2-test-a1b2c3d4"):
    runner, batch, copied = fixture(internal_id=internal_id)
    capture_postprocess(runner, batch, copied, None)
    step = json.loads(next(Path(capture_dir).glob("worker-*.json")).read_text())
    terminal = native_terminal(
        NS(detokenizer=NS(output_token_ids=[7]),
           request_id=internal_id, external_req_id=external_id), "stop", None)
    body = {"model": "fixture", "stream": False, "n": 1,
            "logprobs": True, "top_logprobs": 1,
            "return_token_ids": True, "return_tokens_as_token_ids": True,
            **step["requested"]}
    response = {"id": external_id, "model": "fixture",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "stop_reason": None, "token_ids": [7],
                             "logprobs": {"content": [{
                                 "token": "token_id:7",
                                 "logprob": step["raw_model_logprob"]}]}}],
                "usage": {"completion_tokens": 1}}
    return step, terminal, body, response


class V2CaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        os.chmod(self.temp.name, 0o700)
        os.environ["GRPO_LAB_CAPTURE_DIR"] = self.temp.name

    def tearDown(self):
        os.environ.pop("GRPO_LAB_CAPTURE_DIR", None)
        self.temp.cleanup()

    def test_pinned_render_compiles(self):
        root = Path(__file__).resolve().parents[2] / "benchmarks/.venv/lib/python3.12/site-packages"
        result = render(root)
        self.assertEqual(len(result), 2)
        self.assertIn("capture_postprocess(self, input_batch, async_output", result[
            "vllm/v1/worker/gpu/model_runner.py"])

    def test_committed_selected_score_receipt(self):
        runner, batch, copied = fixture()
        self.assertEqual(runner.vllm_config.parallel_config.ubatch_size, 0)
        self.assertFalse(runner.vllm_config.parallel_config.use_ubatching)
        capture_postprocess(runner, batch, copied, None)
        files = list(Path(self.temp.name).glob("worker-*.json"))
        self.assertEqual(len(files), 1)
        self.assertIn('"position": 0', files[0].read_text())
        self.assertIn('"sampling_logprob": -0.30000001192092896',
                      files[0].read_text())

    def test_explicit_one_ubatch_has_no_microbatching(self):
        runner, batch, copied = fixture()
        runner.vllm_config.parallel_config.ubatch_size = 1
        self.assertFalse(runner.vllm_config.parallel_config.use_ubatching)
        capture_postprocess(runner, batch, copied, None)
        self.assertEqual(len(list(Path(self.temp.name).glob("worker-*.json"))), 1)

    def test_rejects_actual_microbatching(self):
        runner, batch, copied = fixture()
        runner.vllm_config.parallel_config.ubatch_size = 2
        self.assertTrue(runner.vllm_config.parallel_config.use_ubatching)
        with self.assertRaisesRegex(ValueError, "ordinary V2"):
            capture_postprocess(runner, batch, copied, None)

    def test_prefill_row_has_no_receipt(self):
        runner, batch, copied = fixture(count=0)
        capture_postprocess(runner, batch, copied, None)
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])

    def test_rejects_wrong_selected_id(self):
        runner, batch, copied = fixture(score_id=8)
        with self.assertRaisesRegex(ValueError, "selected raw score"):
            capture_postprocess(runner, batch, copied, None)

    def test_rejects_uncommitted_id(self):
        runner, batch, copied = fixture(committed=8)
        with self.assertRaisesRegex(ValueError, "postprocessed token"):
            capture_postprocess(runner, batch, copied, None)

    def test_rejects_speculative_and_dbo(self):
        runner, batch, copied = fixture()
        batch.num_draft_tokens = 1
        with self.assertRaisesRegex(ValueError, "ordinary V2"):
            capture_postprocess(runner, batch, copied, None)

    def test_rejects_async_scheduling(self):
        runner, batch, copied = fixture()
        runner.vllm_config.scheduler_config.async_scheduling = True
        with self.assertRaisesRegex(ValueError, "ordinary V2"):
            capture_postprocess(runner, batch, copied, None)
        batch.num_draft_tokens = 0
        runner.vllm_config.parallel_config.enable_dbo = True
        with self.assertRaisesRegex(ValueError, "ordinary V2"):
            capture_postprocess(runner, batch, copied, None)

    def test_rejects_non_neutral_effective_state(self):
        runner, batch, copied = fixture()
        runner.sampler.sampling_states.top_p.np[0] = 0.8
        with self.assertRaisesRegex(ValueError, "effective V2"):
            capture_postprocess(runner, batch, copied, None)

    def test_randomized_internal_external_join_preserves_worker_receipt(self):
        step, terminal, body, response = join_fixture(self.temp.name)
        joined = bind_captured_completion(
            steps=[step], terminal=terminal, request_body=body,
            response=response, http_status=200)
        self.assertEqual(joined["status"], "complete_neutral_density")
        self.assertEqual(joined["native_request_id"],
                         "chatcmpl-v2-test-a1b2c3d4")
        self.assertEqual(joined["external_request_id"], "chatcmpl-v2-test")
        self.assertEqual(joined["generated_token_ids"], [7])
        self.assertEqual(step["request_id"], "chatcmpl-v2-test-a1b2c3d4")
        saved = json.loads(next(Path(self.temp.name).glob("worker-*.json")).read_text())
        self.assertEqual(saved["request_id"], step["request_id"])

    def test_join_uses_terminal_mapping_without_prefix_guess(self):
        step, terminal, body, response = join_fixture(
            self.temp.name, external_id="outside-31", internal_id="opaque-8e91ab27")
        joined = bind_captured_completion(
            steps=[step], terminal=terminal, request_body=body,
            response=response, http_status=200)
        self.assertEqual(joined["native_request_id"], "opaque-8e91ab27")
        self.assertEqual(joined["external_request_id"], "outside-31")

    def test_duplicate_register_and_worker_receipt_rejected(self):
        runner, batch, copied = fixture()
        params = SamplingParams(temperature=1, top_p=1, top_k=0, logprobs=1)
        with self.assertRaisesRegex(ValueError, "request reuse"):
            register(runner, NS(req_id=batch.req_ids[0], prompt_token_ids=[2, 3],
                                sampling_params=params))
        capture_postprocess(runner, batch, copied, None)
        with self.assertRaises(FileExistsError):
            capture_postprocess(runner, batch, copied, None)

    def test_rejects_worker_internal_id_mismatch(self):
        step, terminal, body, response = join_fixture(self.temp.name)
        for changed in ({"native_request_id": "another-internal"},
                        {"request_id": "chatcmpl-v2-test"}):
            with self.subTest(changed=changed), self.assertRaisesRegex(
                    ValueError, "worker/native request identity"):
                bind_captured_completion(
                    steps=[dict(step, **changed)], terminal=terminal,
                    request_body=body, response=response, http_status=200)

    def test_rejects_terminal_to_http_mapping_mismatch(self):
        step, terminal, body, response = join_fixture(self.temp.name)
        with self.assertRaisesRegex(ValueError, "HTTP/request identity"):
            bind_captured_completion(
                steps=[step], terminal=dict(terminal, request_id="other-external"),
                request_body=body, response=response, http_status=200)
        with self.assertRaisesRegex(ValueError, "worker/native request identity"):
            bind_captured_completion(
                steps=[step], terminal=dict(
                    terminal, native_request_id="other-internal"),
                request_body=body, response=response, http_status=200)

    def test_rejects_duplicate_worker_position(self):
        step, terminal, body, response = join_fixture(self.temp.name)
        duplicate = dict(step)
        terminal = dict(terminal, generated_token_ids=[7, 7])
        response = dict(response, choices=[dict(response["choices"][0],
                                          token_ids=[7, 7],
                                          logprobs={"content": response[
                                              "choices"][0]["logprobs"]["content"] * 2})],
                        usage={"completion_tokens": 2})
        with self.assertRaisesRegex(ValueError, "position gap/duplicate"):
            bind_captured_completion(
                steps=[step, duplicate], terminal=terminal,
                request_body=body, response=response, http_status=200)

    def test_rejects_mixed_worker_ids_even_with_duplicate_tokens(self):
        step, terminal, body, response = join_fixture(self.temp.name)
        second = dict(step, native_request_id="other-internal",
                      request_id="other-internal", position=1)
        terminal = dict(terminal, generated_token_ids=[7, 7])
        with self.assertRaisesRegex(ValueError, "worker/native request identity"):
            bind_captured_completion(
                steps=[step, second], terminal=terminal,
                request_body=body, response=response, http_status=200)


if __name__ == "__main__":
    unittest.main()
