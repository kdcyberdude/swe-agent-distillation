"""CPU geometry/autograd and installed Gemma integration, not CUDA qualification."""

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

PATH = Path(__file__).resolve().parents[1] / "adapters/gemma_tiled_efficient_training_v1.py"
SPEC = importlib.util.spec_from_file_location("tiled_candidate", PATH)
CANDIDATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CANDIDATE)
ORIGINAL_SDPA = torch.nn.functional.scaled_dot_product_attention


class TiledTraining(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(730)
        self.calls = []

    def cpu_primitive(self, q, k, v, **options):
        self.assertFalse(torch.backends.cuda.math_sdp_enabled())
        self.assertFalse(torch.backends.cuda.flash_sdp_enabled())
        self.assertTrue(torch.backends.cuda.mem_efficient_sdp_enabled())
        self.assertEqual(q.shape[1], k.shape[1])
        self.assertFalse(options["is_causal"])
        self.calls.append((tuple(q.shape), tuple(k.shape), options["attn_mask"].detach().clone()))
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            return ORIGINAL_SDPA(q, k, v, **options)

    def compare(self, dim, kv_heads, length, window, chunk):
        q = torch.randn(1, 4, length, dim, dtype=torch.float64, requires_grad=True)
        k = torch.randn(1, kv_heads, length, dim, dtype=torch.float64, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        module = SimpleNamespace(num_key_value_groups=4 // kv_heads, is_causal=True, sliding_window=window)
        mask = CANDIDATE.TrainingMask(length, window)
        with patch.object(CANDIDATE, "QUERY_CHUNK", chunk), patch.object(
                torch.nn.functional, "scaled_dot_product_attention", self.cpu_primitive):
            actual, weights = CANDIDATE.tiled_attention_forward(module, q, k, v, mask, scaling=0.37)
            query = torch.arange(length)[:, None]
            key = torch.arange(length)[None, :]
            allowed = key <= query
            if window is not None:
                allowed &= key > query - window
            logits = (q @ k.repeat_interleave(4 // kv_heads, dim=1).transpose(-1, -2)) * 0.37
            reference = (logits.masked_fill(~allowed, float("-inf")).softmax(-1)
                         @ v.repeat_interleave(4 // kv_heads, dim=1)).transpose(1, 2)
            torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)
            upstream = torch.randn_like(actual)
            grads = torch.autograd.grad(actual, (q, k, v), upstream, retain_graph=True)
        expected = torch.autograd.grad(reference, (q, k, v), upstream)
        for got, want in zip(grads, expected):
            torch.testing.assert_close(got, want, atol=1e-11, rtol=1e-11)
        self.assertIsNone(weights)
        self.assertTrue(actual.is_contiguous())
        # Calls include backward recomputation: the bound must hold in both phases.
        for q_shape, k_shape, tile in self.calls:
            self.assertLessEqual(q_shape[2], chunk)
            self.assertLessEqual(k_shape[2], length if window is None else window + chunk - 1)
            self.assertEqual(tuple(tile.shape), (1, 1, q_shape[2], k_shape[2]))

    def test_full_dim512_offsets_and_tail(self):
        self.compare(512, 1, 7, None, 3)

    def test_sliding_dim256_crops_and_gradients(self):
        self.compare(256, 2, 11, 4, 3)

    def test_actual_1024_tile_and_window_boundaries(self):
        self.compare(2, 2, 1025, 1024, CANDIDATE.QUERY_CHUNK)

    def test_installed_mask_pipeline_is_lazy_at_65536(self):
        config = Gemma4TextConfig.from_pretrained(
            PATH.parents[2] / "models/gemma-4-31b-it-qat-w4a16-ct", local_files_only=True)
        config._attn_implementation = CANDIDATE.register_training_backend()
        inputs = torch.empty(1, 65536, config.hidden_size, device="meta", dtype=torch.bfloat16)
        options = dict(config=config, inputs_embeds=inputs, attention_mask=None,
                       past_key_values=None, position_ids=torch.arange(65536).unsqueeze(0))
        self.assertEqual(create_causal_mask(**options), CANDIDATE.TrainingMask(65536, None))
        self.assertEqual(create_sliding_window_causal_mask(**options), CANDIDATE.TrainingMask(65536, 1024))

    def test_tiny_gemma_full_forward_and_backward(self):
        config = Gemma4TextConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=4, global_head_dim=8, num_global_key_value_heads=1,
            hidden_size_per_layer_input=0, layer_types=["sliding_attention", "full_attention"],
            sliding_window=4, use_cache=False)
        config._attn_implementation = "sdpa"
        reference = Gemma4TextModel(config).double().train()
        actual = copy.deepcopy(reference)
        actual.config._attn_implementation = CANDIDATE.register_training_backend()
        ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8]])
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            want = reference(input_ids=ids, use_cache=False).last_hidden_state
            want.square().mean().backward()
        with patch.object(CANDIDATE, "QUERY_CHUNK", 3), patch.object(
                torch.nn.functional, "scaled_dot_product_attention", self.cpu_primitive):
            got = actual(input_ids=ids, use_cache=False).last_hidden_state
            got.square().mean().backward()
        torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-5)
        for (name, parameter), (other_name, other) in zip(actual.named_parameters(), reference.named_parameters()):
            self.assertEqual(name, other_name)
            if other.grad is not None:
                torch.testing.assert_close(parameter.grad, other.grad, atol=1e-6, rtol=1e-4)

    def test_reject_padding_packing_and_cache(self):
        config = SimpleNamespace(use_bidirectional_attention=None)
        base = dict(batch_size=1, q_length=7, kv_length=7, config=config)
        for options in ({"attention_mask": torch.ones(1, 7)}, {"use_vmap": True},
                        {"q_offset": 7}, {"kv_offset": 1}, {"kv_length": 8}, {"batch_size": 2}):
            with self.subTest(options=list(options)), self.assertRaises(ValueError):
                CANDIDATE.training_mask(**{**base, **options})

    def test_installed_pipeline_rejects_real_packed_positions(self):
        config = Gemma4TextConfig.from_pretrained(
            PATH.parents[2] / "models/gemma-4-31b-it-qat-w4a16-ct", local_files_only=True)
        config._attn_implementation = CANDIDATE.register_training_backend()
        options = dict(config=config, inputs_embeds=torch.empty(1, 7, config.hidden_size, device="meta"),
                       attention_mask=None, past_key_values=None,
                       position_ids=torch.tensor([[0, 1, 2, 0, 1, 2, 3]]))
        for factory in (create_causal_mask, create_sliding_window_causal_mask):
            with self.subTest(factory=factory.__name__), self.assertRaisesRegex(ValueError, "Packed or custom"):
                factory(**options)

    def test_reject_unsupported_attention_and_missing_mask(self):
        q = torch.ones(1, 4, 7, 4)
        module = SimpleNamespace(num_key_value_groups=1, is_causal=True, sliding_window=None)
        for options in ({"dropout": 0.1}, {"position_bias": q}, {"output_attentions": True}, {"is_causal": False}):
            with self.subTest(options=list(options)), self.assertRaises(ValueError):
                CANDIDATE.tiled_attention_forward(module, q, q, q, CANDIDATE.TrainingMask(7, None), **options)
        for mask in (None, CANDIDATE.TrainingMask(7, 4), torch.ones(1, 1, 7, 7)):
            with self.subTest(mask_type=type(mask).__name__), self.assertRaises(ValueError):
                CANDIDATE.tiled_attention_forward(module, q, q, q, mask)


if __name__ == "__main__":
    unittest.main()
