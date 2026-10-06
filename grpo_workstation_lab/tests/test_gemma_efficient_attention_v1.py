"""CPU semantics only; these tests do not qualify a CUDA efficient kernel."""

import importlib.util
import pathlib
import types
import unittest
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


PATH = pathlib.Path(__file__).resolve().parents[1] / "adapters/gemma_efficient_attention_v1.py"
SPEC = importlib.util.spec_from_file_location("candidate", PATH)
CANDIDATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CANDIDATE)
ORIGINAL_SDPA = torch.nn.functional.scaled_dot_product_attention


class Semantics(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(217)

    def compare(self, head_dim, kv_heads, mode, q_length=7, kv_length=7):
        query = torch.randn(1, 4, q_length, head_dim, dtype=torch.float64, requires_grad=True)
        key = torch.randn(1, kv_heads, kv_length, head_dim, dtype=torch.float64, requires_grad=True)
        value = torch.randn_like(key, requires_grad=True)
        module = types.SimpleNamespace(num_key_value_groups=4 // kv_heads,
                                       is_causal=True, sliding_window=3 if mode == "sliding" else None)
        allowed = torch.arange(kv_length)[None, :] <= torch.arange(q_length)[:, None]
        if mode == "sliding":
            allowed &= torch.arange(kv_length)[None, :] > torch.arange(q_length)[:, None] - 3
        mask = None if mode == "implicit" else allowed[None, None]
        if mode == "additive":
            mask = torch.where(mask, 0.0, float("-inf")).to(torch.float64)
        calls = []

        def cpu_fixture(q, k, v, **options):
            self.assertFalse(torch.backends.cuda.math_sdp_enabled())
            self.assertFalse(torch.backends.cuda.flash_sdp_enabled())
            self.assertTrue(torch.backends.cuda.mem_efficient_sdp_enabled())
            self.assertEqual(q.shape[1], k.shape[1])
            self.assertNotIn("enable_gqa", options)
            self.assertIs(options["attn_mask"], mask)
            calls.append(options)
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                return ORIGINAL_SDPA(q, k, v, **options)

        with patch.object(torch.nn.functional, "scaled_dot_product_attention", cpu_fixture):
            actual, weights = CANDIDATE.efficient_attention_forward(
                module, query, key, value, mask, scaling=1.0)
        self.assertIsNone(weights)
        self.assertEqual(len(calls), 1)
        self.assertTrue(actual.is_contiguous())
        expanded_k = key.repeat_interleave(4 // kv_heads, dim=1)
        expanded_v = value.repeat_interleave(4 // kv_heads, dim=1)
        logits = query @ expanded_k.transpose(-1, -2)
        reference = (logits.masked_fill(~allowed, float("-inf")).softmax(-1) @ expanded_v).transpose(1, 2)
        torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)
        upstream = torch.randn_like(actual)
        actual_grads = torch.autograd.grad(actual, (query, key, value), upstream, retain_graph=True)
        expected_grads = torch.autograd.grad(reference, (query, key, value), upstream)
        for got, expected in zip(actual_grads, expected_grads):
            torch.testing.assert_close(got, expected, atol=1e-11, rtol=1e-11)

    def test_full_dim512_implicit_causal(self):
        self.compare(512, 1, "implicit")

    def test_full_dim512_boolean_causal(self):
        self.compare(512, 1, "boolean")

    def test_full_dim512_additive_causal(self):
        self.compare(512, 1, "additive")

    def test_sliding_dim256(self):
        self.compare(256, 2, "sliding")

    def test_prefill_static_cache_crop(self):
        self.compare(512, 1, "implicit", q_length=4, kv_length=7)

    def test_reject_long_unmasked_sliding(self):
        module = types.SimpleNamespace(num_key_value_groups=2, is_causal=True, sliding_window=3)
        with self.assertRaisesRegex(ValueError, "original explicit mask"):
            CANDIDATE.efficient_attention_forward(module, torch.ones(1, 4, 7, 256),
                torch.ones(1, 2, 7, 256), torch.ones(1, 2, 7, 256), None)

    def test_reject_dropout_and_position_bias(self):
        module = types.SimpleNamespace(num_key_value_groups=1, is_causal=True)
        q = torch.ones(1, 4, 2, 512)
        for options in ({"dropout": 0.1}, {"position_bias": q}, {"output_attentions": True}):
            with self.subTest(options=list(options)), self.assertRaises(ValueError):
                CANDIDATE.efficient_attention_forward(module, q, q, q, None, **options)


if __name__ == "__main__":
    unittest.main()
