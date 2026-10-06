"""Compare scores and gradients with the installed vLLM forward body on CPU."""

import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
from qat_bf16_softcap_logprobs_v1 import selected_logprobs


def actual_forward():
    path = ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/logits_processor.py"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "6b0603d67b0c756253c2fdc882a3896d2e873a16e9aa2ef877aabca8d36bdb5f":
        raise RuntimeError("Installed vLLM logit processor source changed")
    cls = next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == "LogitsProcessor")
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    module = ast.Module(body=[node], type_ignores=[])
    scope = {"torch": torch, "VocabParallelEmbedding": object}
    exec(compile(module, str(path), "exec"), scope)
    return scope["forward"]


class SoftcapScoresTests(unittest.TestCase):
    def test_actual_vllm_scores_and_gradients_across_dtypes_caps_and_chunks(self):
        forward = actual_forward()
        for dtype in (torch.bfloat16, torch.float32):
            for cap in (30.0, None):
                for chunk in (1, 17, 128):
                    with self.subTest(dtype=dtype, cap=cap, chunk=chunk):
                        generator = torch.Generator().manual_seed(7)
                        hidden = (torch.randn(129, 512, generator=generator) * 16).to(dtype).requires_grad_()
                        reference = hidden.detach().clone().requires_grad_()
                        ids = torch.randint(512, (129,), generator=generator)
                        positions = torch.arange(1, 129)
                        scores = selected_logprobs(hidden, torch.nn.Identity(), ids, positions,
                                                  chunk_size=chunk, softcap=cap)
                        logits = forward(SimpleNamespace(logits_as_input=True, soft_cap=cap, scale=1.0), None, reference[:-1])
                        expected = logits.float().log_softmax(-1).gather(-1, ids[1:, None]).squeeze(-1)
                        torch.testing.assert_close(scores, expected, rtol=0, atol=0)
                        scores.sum().backward()
                        expected.sum().backward()
                        torch.testing.assert_close(hidden.grad, reference.grad, rtol=0, atol=0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_nonpositive_chunk_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            selected_logprobs(None, None, None, None, chunk_size=0, softcap=30.0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
