"""CPU math substitution tests; actual efficient GPU dispatch remains required."""
import ast
import inspect
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import gemma_local_head8_attention_v1 as candidate
import gemma_tiled_efficient_training_v8 as baseline
import gemma_tiled_efficient_training_v4 as kernel


class LocalHead8(unittest.TestCase):
    def test_forward_and_release_masks_are_unchanged(self):
        self.assertIs(candidate._LocalHead8Backward.forward, baseline._ReleasedInputsBackward.forward)
        self.assertIs(candidate.training_mask, baseline.training_mask)
        self.assertEqual(candidate.QUERY_CHUNK, 1024)
        expected = ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(baseline._ReleasedInputsBackward.backward))))
        actual = ast.parse(ast.unparse(candidate._tree))
        actual.body[0].name = expected.body[0].name
        actual.body[0].decorator_list = expected.body[0].decorator_list
        actual.body[0].body = [node for node in actual.body[0].body if not
            (isinstance(node, ast.Assign) and ast.unparse(node).startswith('head_chunk ='))]
        for node in ast.walk(actual):
            if isinstance(node, ast.Name) and node.id == 'head_chunk': node.id = 'BACKWARD_QUERY_HEAD_CHUNK'
        self.assertEqual(ast.dump(actual), ast.dump(expected))

    def test_local_half_calls_global_and_other_GQA_keep_four_head_fallback(self):
        generator = torch.Generator().manual_seed(2026100407)
        for length, heads, kv, window in ((33, 32, 16, 17), (1025, 8, 4, 17),
                                         (2053, 8, 4, 1024), (33, 8, 1, None), (33, 8, 2, 17)):
            inputs = [torch.randn(1, h, length, 8, generator=generator).mul(.125).to(torch.bfloat16)
                      for h in (heads, kv, kv)]
            dy = torch.randn(1, length, heads, 8, generator=generator).mul(.125).to(torch.bfloat16)
            module = SimpleNamespace(is_causal=True, sliding_window=window, num_key_value_groups=heads // kv)
            outputs, layouts = [], []
            original = kernel._attend
            for backend in (baseline, candidate):
                calls = []
                def attend(q, k, v, q_start, k_start, local_window, scaling):
                    if torch.is_grad_enabled():
                        calls.append((q.shape[1], k.shape[1], q_start, k_start))
                    return original(q, k, v, q_start, k_start, local_window, scaling)
                leaves = [value.detach().requires_grad_() for value in inputs]
                with patch.object(kernel, '_attend', side_effect=attend), \
                     patch.object(kernel, 'sdpa_kernel', side_effect=lambda **kw: sdpa_kernel(backends=[SDPBackend.MATH])), \
                     torch.autograd.graph.save_on_cpu(pin_memory=False):
                    output = backend.tiled_attention_forward(module, *leaves, backend.TrainingMask(length, window), scaling=1.)[0]
                    gradients = torch.autograd.grad(output, leaves, dy)
                outputs.append((output, *gradients)); layouts.append(calls)
            for left, right in zip(*outputs, strict=True):
                self.assertTrue(torch.equal(left, right))
                self.assertTrue(torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))
                self.assertTrue(torch.isfinite(right).all())
            if window is not None and heads // kv == 2:
                self.assertEqual(len(layouts[0]), 2 * len(layouts[1]))
                self.assertTrue(all(q == 8 and k == 4 for q, k, _, _ in layouts[1]))
                if length == 1025:
                    self.assertEqual([row[2:] for row in layouts[1]], [(1024, 1008), (0, 0)])
            else:
                self.assertEqual(layouts[0], layouts[1])
                self.assertTrue(all(row[0] <= 4 for row in layouts[1]))
        self.assertFalse(torch.cuda.is_initialized())

    def test_exact_excluded_window_boundary_and_tail_math(self):
        q = torch.zeros(1, 8, 3, 2, dtype=torch.bfloat16)
        k = torch.zeros(1, 4, 5, 2, dtype=torch.float32)
        v = torch.arange(5, dtype=torch.float32).view(1, 1, 5, 1).expand(1, 4, 5, 2)
        with patch.object(kernel, 'sdpa_kernel', side_effect=lambda **kw: sdpa_kernel(backends=[SDPBackend.MATH])):
            output = kernel._attend(q, k, v, 4, 0, 3, 1.)
        # q=4 admits k=2,3,4; k=q-window=1 is strictly excluded.
        self.assertTrue(torch.equal(output[:, :, 0], torch.full((1, 8, 2), 3., dtype=torch.bfloat16)))
        self.assertTrue(torch.equal(output[:, :, 1], torch.full((1, 8, 2), 3.5, dtype=torch.bfloat16)))
        self.assertTrue(torch.equal(output[:, :, 2], torch.full((1, 8, 2), 4., dtype=torch.bfloat16)))

    def test_invalid_layout_dtype_mask_and_noncausal_dropout_are_rejected(self):
        q = torch.zeros(1, 8, 3, 2, dtype=torch.bfloat16)
        k = torch.zeros(1, 4, 3, 2, dtype=torch.bfloat16)
        module = SimpleNamespace(is_causal=True, sliding_window=17, num_key_value_groups=2)
        for mask, kw in ((candidate.TrainingMask(4, 17), {}), (candidate.TrainingMask(3, 16), {}),
                         (candidate.TrainingMask(3, 17), {'dropout': .1}),
                         (candidate.TrainingMask(3, 17), {'is_causal': False}),
                         (candidate.TrainingMask(3, 17), {'output_attentions': True})):
            with self.assertRaises(ValueError): candidate.tiled_attention_forward(module, q, k, k, mask, **kw)
        with self.assertRaises(ValueError):
            candidate.tiled_attention_forward(module, q, k.float(), k, candidate.TrainingMask(3, 17))
        with self.assertRaises(ValueError):
            candidate.tiled_attention_forward(module, q[:, :7], k, k, candidate.TrainingMask(3, 17))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
