"""Installed vLLM 0.30 sampler density fixture; CPU only, no model weights.

Run with benchmarks/.venv/bin/python. These source pins must be re-reviewed if
vLLM changes. This does not exercise HTTP response capture, EOS/stop token
retention, or live worker settings; those require separate complete-call evidence.
The top-k case selects vLLM's own PyTorch fallback because this
CUDA installation otherwise sends a CPU tensor to its Triton kernel.
"""

import hashlib
import importlib.metadata
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from vllm import SamplingParams
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.sampler import Sampler
from vllm.v1.sample.ops import topk_topp_sampler

SOURCE_SHA256 = {
    "vllm/v1/sample/sampler.py": "f95805b2c6d06218c724826aa5f881a606e8d0a534a566aee7c85948520dd216",
    "vllm/v1/sample/metadata.py": "6582cfe1a240c7ddb975f0ef6dd7dcd28dcf0fc7670394390250013977aa7ffd",
    "vllm/v1/sample/ops/topk_topp_sampler.py": "13ea4359832bc914492330958ec4f5ac140f408b8f410cc05c6eaf7ddcd70be4",
    "vllm/v1/sample/ops/penalties.py": "4debfcf247b3887478d2b9ec98f108756bbed2805462777ef6b56f3bdf4ce682",
    "vllm/v1/worker/gpu_input_batch.py": "18cf455c9d0eea61cc581c7932f2e6cd09786914e82dd35eef1c1430da359a0f",
    "vllm/sampling_params.py": "f21efc98bf8ce8aab88eb67adb4207285e509a167d976e14d3e2e8282e024bea",
}
LOGITS = torch.tensor([[0.0, 1.0, 2.0, 3.0]], dtype=torch.float32)


def metadata(*, temperature=1.0, top_k=None, presence=0.0):
    return SamplingMetadata(
        temperature=torch.tensor([temperature]), all_greedy=False,
        all_random=True, top_p=None,
        top_k=None if top_k is None else torch.tensor([top_k], dtype=torch.int32),
        generators={0: torch.Generator().manual_seed(2)}, max_num_logprobs=0,
        no_penalties=presence == 0,
        prompt_token_ids=None if presence == 0 else torch.tensor([[2]]),
        frequency_penalties=torch.tensor([0.0]),
        presence_penalties=torch.tensor([presence]),
        repetition_penalties=torch.tensor([1.0]), output_token_ids=[[]],
        allowed_token_ids_mask=None, bad_words_token_ids={},
        logitsprocs=LogitsProcessors(),
    )


def sample_scores(**kwargs):
    output = Sampler(logprobs_mode="raw_logprobs")(LOGITS.clone(), metadata(**kwargs))
    selected = int(output.sampled_token_ids[0, 0])
    assert int(output.logprobs_tensors.logprob_token_ids[0, 0]) == selected
    raw = float(output.logprobs_tensors.logprobs[0, 0])
    return selected, raw


class InstalledSamplerDensityTest(unittest.TestCase):
    def test_exact_installed_version_and_sources(self):
        self.assertEqual(importlib.metadata.version("vllm"), "0.30.0")
        import vllm
        root = Path(vllm.__file__).resolve().parent
        for relative, expected in SOURCE_SHA256.items():
            self.assertEqual(hashlib.sha256((root.parent / relative).read_bytes()).hexdigest(), expected)

    def test_neutral_request_values_and_effective_metadata(self):
        params = SamplingParams(temperature=1, top_p=1, top_k=0, min_p=0,
                                presence_penalty=0, frequency_penalty=0,
                                repetition_penalty=1)
        self.assertEqual((params.temperature, params.top_p, params.top_k, params.min_p),
                         (1, 1, 0, 0))
        effective = metadata()
        self.assertIsNone(effective.top_p)
        self.assertIsNone(effective.top_k)
        self.assertTrue(effective.no_penalties)
        self.assertIsNone(effective.allowed_token_ids_mask)
        self.assertFalse(effective.bad_words_token_ids)
        self.assertFalse(effective.logitsprocs.argmax_invariant)
        self.assertFalse(effective.logitsprocs.non_argmax_invariant)

    def test_neutral_selected_raw_equals_sampling_density(self):
        selected, raw = sample_scores()
        actual_density = float(torch.log_softmax(LOGITS, dim=-1)[0, selected])
        self.assertAlmostEqual(raw, actual_density, places=6)
        self.assertTrue(math.isfinite(raw))

    def test_temperature_diverges_from_returned_raw(self):
        selected, raw = sample_scores(temperature=2.0)
        sampled_density = float(torch.log_softmax(LOGITS / 2, dim=-1)[0, selected])
        self.assertAlmostEqual(raw, float(torch.log_softmax(LOGITS, dim=-1)[0, selected]), places=6)
        self.assertGreater(abs(raw - sampled_density), 0.05)

    def test_top_k_diverges_via_production_pytorch_fallback(self):
        # This is vLLM's own fallback branch, not an imitation of its filter.
        with patch.object(topk_topp_sampler, "HAS_TRITON", False):
            selected, raw = sample_scores(top_k=2)
        self.assertIn(selected, (2, 3))
        masked = LOGITS.clone()
        masked[0, :2] = float("-inf")
        sampled_density = float(torch.log_softmax(masked, dim=-1)[0, selected])
        self.assertAlmostEqual(raw, float(torch.log_softmax(LOGITS, dim=-1)[0, selected]), places=6)
        self.assertGreater(abs(raw - sampled_density), 0.05)

    def test_presence_penalty_diverges_from_returned_raw(self):
        selected, raw = sample_scores(presence=1.0)
        processed = LOGITS.clone()
        processed[0, 2] -= 1.0  # Prompt contains token 2 once.
        sampled_density = float(torch.log_softmax(processed, dim=-1)[0, selected])
        self.assertAlmostEqual(raw, float(torch.log_softmax(LOGITS, dim=-1)[0, selected]), places=6)
        self.assertGreater(abs(raw - sampled_density), 0.05)


if __name__ == "__main__":
    unittest.main()
