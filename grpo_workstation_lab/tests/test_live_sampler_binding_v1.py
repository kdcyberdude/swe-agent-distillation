"""CPU fakes for worker-row and final HTTP joining; no service or model."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
from vllm import SamplingParams
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.metadata import SamplingMetadata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import live_sampler_binding_v1 as binding


REQUEST = "chatcmpl-test"


def worker_step(position, raw=-0.2, *, row=0, req_ids=None, committed=None,
                spec=None, async_scheduling=False, selected=7):
    params = SamplingParams(temperature=1, top_p=1, top_k=0, min_p=0,
                            logprobs=1)
    meta = SamplingMetadata(
        temperature=torch.tensor([1.]), all_greedy=False, all_random=True,
        top_p=None, top_k=None, generators={}, max_num_logprobs=1,
        no_penalties=True, prompt_token_ids=None,
        frequency_penalties=torch.tensor([0.]),
        presence_penalties=torch.tensor([0.]),
        repetition_penalties=torch.tensor([1.]), output_token_ids=[[]],
        allowed_token_ids_mask=None, bad_words_token_ids={},
        logitsprocs=LogitsProcessors())
    output = SimpleNamespace(sampled_token_ids=torch.tensor([[7]]),
                             logprobs_tensors=SimpleNamespace(
                                 logprob_token_ids=torch.tensor([[selected]]),
                                 logprobs=torch.tensor([[raw]])))
    return binding.bind_worker_step(
        request_id=REQUEST, req_ids=[REQUEST] if req_ids is None else req_ids,
        row=row, position=position, params=params, metadata=meta,
        sampler_output=output, committed_ids=[7] if committed is None else committed,
        spec_decode_metadata=spec, logprobs_mode="raw_logprobs",
        async_scheduling=async_scheduling)


def response(scores=(-0.2, -0.3), reason="tool_calls"):
    return {"id": REQUEST, "model": "fixture-model",
            "choices": [{"index": 0, "finish_reason": reason,
            "stop_reason": 7, "token_ids": [7, 7],
            "logprobs": {"content": [{"token": "token_id:7", "logprob": s}
                                      for s in scores]}}],
            "usage": {"completion_tokens": 2}}


def complete(**kwargs):
    request_body = {"model": "fixture-model", "stream": False, "n": 1,
                    "logprobs": True, "top_logprobs": 1,
                    "return_token_ids": True, "return_tokens_as_token_ids": True,
                    "temperature": 1, "top_p": 1, "top_k": 0, "min_p": 0,
                    "presence_penalty": 0, "frequency_penalty": 0,
                    "repetition_penalty": 1}
    return binding.bind_http_completion(request_body=request_body, **kwargs)


class LiveBindingTest(unittest.TestCase):
    def test_repeated_ids_distinct_scores_and_tool_terminal(self):
        steps = [worker_step(0), worker_step(1, -.3)]
        result = complete(
            request_id=REQUEST, steps=steps, response=response(),
            http_status=200, native_finish_reason="stop")
        self.assertEqual(result["status"], "complete_neutral_density")
        for actual, expected in zip(result["sampling_logprobs"], (-.2, -.3)):
            self.assertAlmostEqual(actual, expected, places=6)
        self.assertEqual(result["terminal_token_id"], 7)

    def test_worker_row_commit_and_route_required(self):
        for kwargs, pattern in (({"req_ids": ["other"]}, "request/row"),
                                ({"committed": []}, "discarded"),
                                ({"selected": 6}, "selected score row"),
                                ({"spec": object()}, "ordinary"),
                                ({"async_scheduling": True}, "ordinary")):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, pattern):
                worker_step(0, **kwargs)

    def test_position_gap_or_duplicate_fails(self):
        for positions in ((0, 0), (0, 2)):
            with self.subTest(positions=positions), self.assertRaisesRegex(
                    ValueError, "position gap/duplicate"):
                complete(
                    request_id=REQUEST,
                    steps=[worker_step(positions[0]), worker_step(positions[1], -.3)],
                    response=response(), http_status=200, native_finish_reason="stop")

    def test_swapped_scores_with_repeated_ids_fail(self):
        with self.assertRaisesRegex(ValueError, "score differs at position 0"):
            complete(
                request_id=REQUEST, steps=[worker_step(0), worker_step(1, -.3)],
                response=response((-.3, -.2)), http_status=200,
                native_finish_reason="stop")

    def test_missing_terminal_token_and_unclean_reason_fail(self):
        steps = [worker_step(0), worker_step(1, -.3)]
        incomplete = response()
        incomplete["choices"][0]["token_ids"].pop()
        incomplete["choices"][0]["logprobs"]["content"].pop()
        incomplete["usage"]["completion_tokens"] = 1
        with self.assertRaisesRegex(ValueError, "token count"):
            complete(request_id=REQUEST, steps=steps,
                                         response=incomplete, http_status=200,
                                         native_finish_reason="stop")
        for reason in ("error", "abort", "repetition", "bogus"):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                complete(request_id=REQUEST, steps=steps,
                                             response=response(reason=reason),
                                             http_status=200,
                                             native_finish_reason=reason)

    def test_http_identity_and_status_required(self):
        for bad in ({"id": "other"}, {"choices": []}):
            body = response()
            body.update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                complete(request_id=REQUEST,
                                             steps=[worker_step(0), worker_step(1, -.3)],
                                             response=body, http_status=200,
                                             native_finish_reason="stop")
        with self.assertRaisesRegex(ValueError, "HTTP/request"):
            complete(request_id=REQUEST,
                                         steps=[worker_step(0), worker_step(1, -.3)],
                     response=response(), http_status=500,
                     native_finish_reason="stop")

    def test_http_worker_control_drift_rejected(self):
        body = {"model": "fixture-model", "stream": False, "n": 1,
                "logprobs": True, "top_logprobs": 1,
                "return_token_ids": True, "return_tokens_as_token_ids": True,
                "temperature": 2, "top_p": 1, "top_k": 0, "min_p": 0,
                "presence_penalty": 0, "frequency_penalty": 0,
                "repetition_penalty": 1}
        with self.assertRaisesRegex(ValueError, "sampling controls differ"):
            binding.bind_http_completion(
                request_id=REQUEST, request_body=body,
                steps=[worker_step(0), worker_step(1, -.3)],
                response=response(), http_status=200,
                native_finish_reason="stop")


if __name__ == "__main__":
    unittest.main()
