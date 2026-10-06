"""Three CPU layout/hook/lifetime checks; no CUDA context/capture/replay."""
import contextlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import torch
import attention_inner_FW_VJP_cuda_graph_v1 as c


class Header:
    """Tensor-free metadata; CUDA-shaped header has no device storage."""
    def __init__(self, shape, dtype, stride=None):
        self.shape, self.dtype = tuple(shape), dtype
        self.ndim, self.device = len(shape), torch.device('cuda', 5)
        if stride is None:
            stride = []; size = 1
            for dim in reversed(shape): stride.insert(0, size); size *= dim
        self._stride = tuple(stride)
    def stride(self): return self._stride
    def element_size(self): return 2 if self.dtype == torch.bfloat16 else 4
    def storage_offset(self): return 0


def headers():
    q = Header((1, 4, 575, 512), torch.bfloat16)
    k = Header((1, 1, 8767, 512), torch.float32)
    return q, k, k, q


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())
    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_real_static_layout_extent_bounds_and_bad_inputs(self):
        values = headers()
        key, size = c.exact_key(*values, 8192, 0, None, .125)
        self.assertEqual(size, 2 * (4 * 575 * 512 * 2) + 2 * (8767 * 512 * 4))
        self.assertEqual(key[1:], (8192, 0, None, .125))
        self.assertEqual(c.stride_storage_bytes((2, 3), (1, 4), 2), 20)
        for shape, stride in (((2, 3), (-1, 2)), ((2, 3), (0, 1)), ((2, 3), (1, 1))):
            with self.assertRaises(ValueError): c.stride_storage_bytes(shape, stride, 2)
        large = Header((1, 4, 575, 512), torch.bfloat16, (1, 2**28, 512, 1))
        with self.assertRaisesRegex(ValueError, 'stride extent'): c.exact_key(large, values[1], values[2], large, 8192, 0, None, .125)
        long = Header((1, 1, 32768, 512), torch.float32)
        with self.assertRaisesRegex(ValueError, 'bounded original'): c.exact_key(values[0], long, long, values[3], 32193, 0, None, .125)

    def test_default_exact_dispatch_and_active_hook_CPU_refusal_before_CUDA(self):
        q = torch.ones((1, 4, 2, 2), dtype=torch.bfloat16)
        k, v = torch.ones((1, 1, 2, 2)), torch.ones((1, 1, 2, 2))
        calls = []
        # Tiny CPU dispatch fixture only; original forced EFFICIENT SDPA remains unchanged.
        def fixture(q, k, v, *args):
            calls.append(args); return (q.float() + k.sum() * v.sum()).to(q.dtype)
        with patch.object(c.kernel, '_attend', side_effect=fixture), \
                patch.object(torch.cuda, 'device', side_effect=AssertionError('No CUDA in CPU checks')), \
                patch.object(torch.cuda, 'CUDAGraph', side_effect=AssertionError('No graph creation')):
            baseline = c.original_inner(q, k, v, q, 0, 0, None, .5)
            instance = c.SingleInnerGraph()
            actual = instance.run(q, k, v, q, 0, 0, None, .5)
            self.assertEqual(calls, [(0, 0, None, .5), (0, 0, None, .5)])
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(baseline, actual)))
            self.assertEqual(instance.clear(), {'program_references_cleared': True, 'GPU_touched': False})
            with torch.autograd.graph.save_on_cpu():
                with self.assertRaisesRegex(RuntimeError, 'refuses active saved-tensor hooks'):
                    c.SingleInnerGraph(enabled=True).run(*headers(), 8192, 0, None, .125)
            with self.assertRaisesRegex(ValueError, 'admitted CUDA'):
                q = torch.ones((1, 4, 1, 512), dtype=torch.bfloat16)
                kv = torch.ones((1, 1, 1, 512))
                c.SingleInnerGraph(enabled=True).run(q, kv, kv, q, 0, 0, None, .125)

    def test_proxy_fresh_outputs_exact_key_and_failure_clear_lifecycle(self):
        instance = c.SingleInnerGraph(enabled=True); events = []
        class Graph:
            def replay(self): events.append('replay')
            def reset(self): events.append('reset')
            def pool(self): return (1, 2)
        @contextlib.contextmanager
        def device(_): yield
        def capture(inputs, args, metadata, size):
            instance._graph, instance._key, instance._device = Graph(), metadata, inputs[0].device
            instance._static = tuple(SimpleNamespace(copy_=lambda _: None) for _ in inputs)
            instance._results = (torch.arange(4, dtype=torch.bfloat16).reshape(2, 2),)
        with patch.object(instance, '_capture', side_effect=capture), patch.object(instance, '_pool_bytes', return_value=0), \
                patch.object(torch.cuda, 'device', side_effect=device), patch.object(torch.cuda, 'synchronize'), \
                patch.object(torch, 'are_deterministic_algorithms_enabled', return_value=True), \
                patch.object(torch, 'is_deterministic_algorithms_warn_only_enabled', return_value=False), \
                patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8'):
            result = instance.run(*headers(), 8192, 0, None, .125)
            self.assertNotEqual(result[0].data_ptr(), instance._results[0].data_ptr())
            self.assertEqual(result[0].stride(), instance._results[0].stride())
            changed = list(headers()); changed[0] = Header(changed[0].shape, changed[0].dtype, (1177600, 294400, 512, 1))
            # Different metadata requires refusal/clear rather than a second cached graph.
            changed[0]._stride = (1177601, 294400, 512, 1)
            with self.assertRaisesRegex(ValueError, 'One exact'): instance.run(*changed, 8192, 0, None, .125)
            self.assertEqual(events, ['replay', 'reset']); self.assertEqual(instance._static, ())
            self.assertTrue(torch.equal(result[0], torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)))
        instance._poisoned = True
        with patch.object(torch.cuda, 'device', side_effect=AssertionError('No guessed poisoned cleanup')):
            with self.assertRaisesRegex(ValueError, 'Failed capture'): instance.clear()


if __name__ == '__main__': unittest.main()
