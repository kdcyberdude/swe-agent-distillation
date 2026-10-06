"""CPU dispatch boundaries and small MATH gradients; no fullmodel/GPU proof."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import gemma_short_local_head8_attention_v1 as candidate
import gemma_tiled_efficient_training_v8 as baseline
import gemma_tiled_efficient_training_v4 as kernel


class ShortLocalHead8(unittest.TestCase):
    def setUp(self):
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()
        self.previous = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True, warn_only=False)
        self.environment = patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'})
        self.environment.start()

    def tearDown(self):
        self.environment.stop(); torch.use_deterministic_algorithms(self.previous[0], warn_only=self.previous[1])
        self.assertFalse(torch.cuda.is_initialized())

    def test_exact_forward_mask_and_no_saved_tensor_dispatch_unpack(self):
        self.assertIs(candidate._GuardedLocalHead8Backward.forward, baseline._ReleasedInputsBackward.forward)
        self.assertIs(candidate.training_mask, baseline.training_mask)
        import inspect
        self.assertNotIn('saved_tensors', inspect.getsource(candidate))

    def test_16384_inclusive_all_long_global_and_other_groups_original_dispatch(self):
        marker = object()
        for query_length, key_length, heads, kv, window, expected in (
            (2053, 2053, 32, 16, 1024, True), (16384, 16384, 32, 16, 1024, True),
            (16385, 16385, 32, 16, 1024, False), (32768, 32768, 32, 16, 1024, False),
            (8, 32768, 32, 16, 1024, False), (2053, 2053, 32, 16, None, False),
            (2053, 2053, 32, 8, 1024, False)):
            query = torch.empty(1, heads, query_length, 256, device='meta')
            key = torch.empty(1, kv, key_length, 256, device='meta')
            module = SimpleNamespace(sliding_window=window)
            with self.subTest(case=(query_length, key_length, heads, kv, window)), \
                    patch.object(candidate._GuardedLocalHead8Backward, 'apply', return_value=marker) as short, \
                    patch.object(baseline, 'tiled_attention_forward', return_value=(marker, None)) as original:
                self.assertEqual(candidate.tiled_attention_forward(module, query, key, key, 'CPU_MASK',
                    scaling=.25, is_causal=True, CPU_keyword='preserved'), (marker, None))
                self.assertEqual(short.call_count, int(expected)); self.assertEqual(original.call_count, int(not expected))
                if not expected:
                    self.assertEqual(original.call_args.kwargs, {'dropout': 0., 'scaling': .25,
                        'is_causal': True, 'position_bias': None, 'CPU_keyword': 'preserved'})

    def test_COMMON_refusal_before_forward_and_backward(self):
        query = torch.zeros(1, 8, 3, 2, dtype=torch.bfloat16); key = query[:, :4]
        module = SimpleNamespace(sliding_window=17)
        for requested, warn, workspace in ((False, False, ':4096:8'), (True, True, ':4096:8'), (True, False, ':16:8')):
            torch.use_deterministic_algorithms(requested, warn_only=warn)
            with self.subTest(requested=requested, warn=warn, workspace=workspace), \
                    patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': workspace}), \
                    patch.object(candidate._GuardedLocalHead8Backward, 'apply', side_effect=AssertionError('Must refuse before forward')), \
                    patch.object(candidate.local._LocalHead8Backward, 'backward', side_effect=AssertionError('Must refuse before backward')):
                with self.assertRaisesRegex(ValueError, 'COMMON'): candidate.tiled_attention_forward(module, query, key, key, None)
                with self.assertRaisesRegex(ValueError, 'COMMON'): candidate._GuardedLocalHead8Backward.backward(None, None)
                with self.assertRaisesRegex(ValueError, 'COMMON'): candidate.register_training_backend()

    def test_small_math_forward_and_all_gradient_bytes_layout_window_tail(self):
        generator = torch.Generator().manual_seed(2026100407)
        for length, heads, kv, window in ((33, 32, 16, 17), (1025, 8, 4, 17),
                                         (33, 8, 1, None), (33, 8, 2, 17)):
            values = [torch.randn(1, h, length, 8, generator=generator).mul(.125).to(torch.bfloat16) for h in (heads, kv, kv)]
            dy = torch.randn(1, length, heads, 8, generator=generator).mul(.125).to(torch.bfloat16)
            module = SimpleNamespace(is_causal=True, sliding_window=window, num_key_value_groups=heads // kv)
            outputs, layouts = [], []
            original = kernel._attend
            for backend in (baseline, candidate):
                calls = []
                def attend(q, k, v, start, k_start, local_window, scaling):
                    if torch.is_grad_enabled(): calls.append((q.shape[1], k.shape[1], start, k_start))
                    return original(q, k, v, start, k_start, local_window, scaling)
                leaves = [value.detach().requires_grad_() for value in values]
                with patch.object(kernel, '_attend', side_effect=attend), \
                        patch.object(kernel, 'sdpa_kernel', side_effect=lambda **kw: sdpa_kernel(backends=[SDPBackend.MATH])), \
                        torch.autograd.graph.save_on_cpu(pin_memory=False):
                    output = backend.tiled_attention_forward(module, *leaves, backend.TrainingMask(length, window), scaling=1.)[0]
                    gradients = torch.autograd.grad(output, leaves, dy)
                outputs.append((output, *gradients)); layouts.append(calls)
            for left, right in zip(*outputs, strict=True):
                self.assertTrue(torch.isfinite(right).all())
                self.assertTrue(torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))
            if window is not None and heads // kv == 2:
                self.assertEqual(len(layouts[0]), 2 * len(layouts[1]))
                self.assertTrue(all(q == 8 and k == 4 for q, k, _, _ in layouts[1]))
                if length == 1025: self.assertEqual([row[2:] for row in layouts[1]], [(1024, 1008), (0, 0)])
            else: self.assertEqual(layouts[0], layouts[1])

    def test_original_invalid_dtype_mask_dropout_layout_guards(self):
        q = torch.zeros(1, 8, 3, 2, dtype=torch.bfloat16); k = q[:, :4]
        module = SimpleNamespace(is_causal=True, sliding_window=17, num_key_value_groups=2)
        for mask, keywords in ((candidate.TrainingMask(4, 17), {}), (candidate.TrainingMask(3, 16), {}),
            (candidate.TrainingMask(3, 17), {'dropout': .1}), (candidate.TrainingMask(3, 17), {'is_causal': False})):
            with self.assertRaises(ValueError): candidate.tiled_attention_forward(module, q, k, k, mask, **keywords)
        with self.assertRaises(ValueError): candidate.tiled_attention_forward(module, q, k.float(), k, candidate.TrainingMask(3, 17))
        with self.assertRaises(ValueError): candidate.tiled_attention_forward(module, q[:, :7], k, k, candidate.TrainingMask(3, 17))


if __name__ == '__main__': unittest.main()
