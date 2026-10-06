"""CPU-only tests of the read-only live sampler witness interface."""

import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
from vllm import SamplingParams
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.sampler import Sampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import live_sampler_density_capture_v1 as capture


def metadata(*, temperature=1.0, top_p=None, top_k=None, presence=0.0):
    return SamplingMetadata(
        temperature=torch.tensor([temperature]), all_greedy=False,
        all_random=True, top_p=None if top_p is None else torch.tensor([top_p]),
        top_k=None if top_k is None else torch.tensor([top_k]),
        generators={0: torch.Generator().manual_seed(2)}, max_num_logprobs=0,
        no_penalties=presence == 0,
        prompt_token_ids=None if presence == 0 else torch.tensor([[2]]),
        frequency_penalties=torch.tensor([0.0]),
        presence_penalties=torch.tensor([presence]),
        repetition_penalties=torch.tensor([1.0]), output_token_ids=[[]],
        allowed_token_ids_mask=None, bad_words_token_ids={},
        logitsprocs=LogitsProcessors(),
    )


def step(*, temperature=1.0, top_p=1.0, top_k=0, presence=0.0):
    params = SamplingParams(temperature=temperature, top_p=top_p, top_k=top_k,
                            min_p=0, presence_penalty=presence,
                            frequency_penalty=0, repetition_penalty=1)
    meta = metadata(temperature=temperature,
                    top_p=None if top_p == 1 else top_p,
                    top_k=None if top_k == 0 else top_k,
                    presence=presence)
    logits = torch.tensor([[0., 1., 2., 3.]])
    output = Sampler(logprobs_mode="raw_logprobs")(logits, meta)
    token = int(output.sampled_token_ids[0, 0])
    assert int(output.logprobs_tensors.logprob_token_ids[0, 0]) == token
    raw = float(output.logprobs_tensors.logprobs[0, 0])
    return capture.capture_step(params=params, metadata=meta, index=0,
                                sampled_id=token, raw_logprob=raw,
                                logprobs_mode="raw_logprobs")


class LiveSamplerCaptureTest(unittest.TestCase):
    def test_neutral_actual_sampler_and_terminal_retention(self):
        first, terminal = step(), step()
        ids = [first["sampled_token_id"], terminal["sampled_token_id"]]
        result = capture.finish_call(steps=[first, terminal], returned_ids=ids,
                                     finish_reason="stop", stop_reason=ids[-1],
                                     completion_tokens=2)
        self.assertEqual(result["status"], "complete_neutral_density")
        self.assertEqual(result["terminal_token_id"], ids[-1])
        self.assertEqual(result["raw_model_logprobs"], result["sampling_logprobs"])
        self.assertTrue(all(math.isfinite(x) for x in result["sampling_logprobs"]))

    def test_effective_temperature_top_p_top_k_presence_rejected(self):
        for kwargs in ({"temperature": 2.}, {"top_p": .8},
                       {"top_k": 2}, {"presence": 1.}):
            with self.subTest(kwargs=kwargs):
                if "top_k" in kwargs or "top_p" in kwargs:
                    # The installed CUDA build cannot run its Triton filter on CPU.
                    # Metadata rejection occurs before GPU filter selection.
                    params = SamplingParams(temperature=1, top_p=kwargs.get("top_p", 1),
                                            top_k=kwargs.get("top_k", 0), min_p=0)
                    meta = metadata(top_p=kwargs.get("top_p"),
                                    top_k=kwargs.get("top_k"))
                    item = capture.capture_step(params=params, metadata=meta, index=0,
                                                sampled_id=2, raw_logprob=-1.,
                                                logprobs_mode="raw_logprobs")
                else:
                    item = step(**kwargs)
                self.assertIsNone(item["sampling_logprob"])
                with self.assertRaisesRegex(ValueError, "sampling density unavailable"):
                    capture.finish_call(steps=[item], returned_ids=[item["sampled_token_id"]],
                                        finish_reason="length", stop_reason=None,
                                        completion_tokens=1)

    def test_request_effective_mismatch_fails(self):
        params = SamplingParams(temperature=1, top_p=1, top_k=0)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            capture.capture_step(params=params, metadata=metadata(temperature=2),
                                 index=0, sampled_id=2, raw_logprob=-1.,
                                 logprobs_mode="raw_logprobs")

    def test_mask_and_processor_activity_unavailable(self):
        params = SamplingParams(temperature=1, top_p=1, top_k=0)
        meta = metadata()
        meta.allowed_token_ids_mask = torch.zeros((1, 4), dtype=torch.bool)
        item = capture.capture_step(params=params, metadata=meta, index=0,
                                    sampled_id=2, raw_logprob=-1.,
                                    logprobs_mode="raw_logprobs")
        self.assertIsNone(item["sampling_logprob"])
        meta.allowed_token_ids_mask = None
        meta.logitsprocs = SimpleNamespace(argmax_invariant=[object()],
                                          non_argmax_invariant=[])
        item = capture.capture_step(params=params, metadata=meta, index=0,
                                    sampled_id=2, raw_logprob=-1.,
                                    logprobs_mode="raw_logprobs")
        self.assertIsNone(item["sampling_logprob"])

    def test_missing_hidden_or_duplicate_terminal_fails(self):
        item = step()
        for returned in ([], [item["sampled_token_id"]] * 2):
            with self.subTest(returned=returned), self.assertRaises(ValueError):
                capture.finish_call(steps=[item], returned_ids=returned,
                                    finish_reason="stop", stop_reason=None,
                                    completion_tokens=len(returned))

    def test_missing_terminal_decision_and_wrong_mode_fail(self):
        item = step()
        with self.assertRaisesRegex(ValueError, "finish reason"):
            capture.finish_call(steps=[item], returned_ids=[item["sampled_token_id"]],
                                finish_reason=None, stop_reason=None,
                                completion_tokens=1)
        with self.assertRaisesRegex(ValueError, "raw model"):
            capture.capture_step(params=SamplingParams(), metadata=metadata(),
                                 index=0, sampled_id=1, raw_logprob=-1,
                                 logprobs_mode="processed_logprobs")

    def test_only_clean_installed_terminal_reasons_pass(self):
        item = step()
        token = item["sampled_token_id"]
        for reason in ("stop", "length"):
            with self.subTest(reason=reason):
                result = capture.finish_call(steps=[item], returned_ids=[token],
                                             finish_reason=reason, stop_reason=None,
                                             completion_tokens=1)
                self.assertEqual(result["finish_reason"], reason)
        for reason in ("error", "abort", "repetition", "bogus"):
            with self.subTest(reason=reason), self.assertRaisesRegex(
                    ValueError, f"unclean terminal finish reason: {reason}"):
                capture.finish_call(steps=[item], returned_ids=[token],
                                    finish_reason=reason, stop_reason=None,
                                    completion_tokens=1)


if __name__ == "__main__":
    unittest.main()
