"""Tiny CPU order/lifetime checks; CUDA addition exactness is an actual probe gate."""
import ast
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ADAPTERS = Path(__file__).resolve().parents[1] / 'adapters'
sys.path.insert(0, str(ADAPTERS))
import torch
import gemma_V8_four_stream_GPU_KV_accum_component_v1 as candidate
import gemma_V8_four_stable_streams_component_v1 as baseline


class Checks(unittest.TestCase):
    def tearDown(self):
        self.assertIsNone(candidate._streams)
        self.assertIsNone(candidate._drain_stream)
        self.assertFalse(torch.cuda.is_initialized())

    def test_default_scope_and_long_fallback_perform_no_auxiliary_CUDA_work(self):
        query = SimpleNamespace(device=SimpleNamespace(type='cuda'), dtype=torch.bfloat16,
            shape=(1, 32, 32768, 512))
        key = SimpleNamespace(shape=(1, 4, 32768, 512), dtype=torch.bfloat16)
        with patch.object(torch.cuda, 'Stream', side_effect=AssertionError('No auxiliary stream default/fallback')), \
                patch.object(candidate.original, 'tiled_attention_forward', return_value='original') as fallback:
            with candidate.stream_scope('cuda:0'):
                self.assertEqual(candidate.tiled_attention_forward(SimpleNamespace(sliding_window=None),
                    query, key, key, None), 'original')
            candidate._streams, candidate._drain_stream = (object(),) * 4, object()
            try:
                self.assertEqual(candidate.tiled_attention_forward(SimpleNamespace(sliding_window=None),
                    query, key, key, None), 'original')
            finally:
                candidate._streams = candidate._drain_stream = None
        self.assertEqual(fallback.call_count, 2)
        self.assertFalse(candidate.backward_readout()['auxiliary_tensor_work'])

    def test_tiny_actual_FP32_add_sequence_is_ordered_and_source_grads_recorded(self):
        key = torch.zeros((1, 1, 1, 1), dtype=torch.float32)
        value = torch.zeros_like(key)
        drain = object()
        log = []
        bounds = (0, 4, 0, 1, 0, 1, 0)
        control_key, control_value = key.clone(), value.clone()
        with patch.object(candidate, '_drain_stream', drain), patch.object(torch.cuda, 'stream', return_value=nullcontext()), \
                patch.object(torch.Tensor, 'record_stream', side_effect=lambda stream: log.append(stream)):
            for k, v in ((1e20, -1e20), (-1e20, 1e20), (1., -1.)):
                dk = torch.full_like(key, k)
                dv = torch.full_like(value, v)
                candidate._enqueue_KV(key, value, (None, dk, dv), bounds)
                control_key.add_(dk)
                control_value.add_(dv)
        self.assertEqual(log, [drain] * 6)
        self.assertTrue(torch.equal(key.view(torch.int32), control_key.view(torch.int32)))
        self.assertTrue(torch.equal(value.view(torch.int32), control_value.view(torch.int32)))
        self.assertEqual(key.item(), 1.)
        self.assertEqual(value.item(), -1.)

    def test_all_five_streams_fenced_and_state_cleared_even_on_failure(self):
        for failed in (None, 2, 0):
            log = []
            class Stream:
                def __init__(self, index): self.cuda_stream = self.index = index
                def synchronize(self):
                    log.append(self.index)
                    if self.index == failed: raise RuntimeError('tiny fence failure')
            streams = iter(Stream(i) for i in range(5))
            with patch.object(torch.cuda, 'Stream', side_effect=lambda **kwargs: next(streams)):
                def run():
                    with candidate.stream_scope('cuda:0', enabled=True):
                        self.assertEqual(len(candidate._streams), 4)
                        self.assertEqual(candidate._drain_stream.cuda_stream, 0)
                        with self.assertRaisesRegex(RuntimeError, 'cannot nest'):
                            with candidate.stream_scope('cuda:0'): pass
                if failed is None: run()
                else:
                    with self.assertRaisesRegex(RuntimeError, 'tiny fence failure'): run()
            self.assertEqual(sorted(log), list(range(5)))
            self.assertIsNone(candidate._streams)
            self.assertIsNone(candidate._drain_stream)
            self.assertTrue(candidate.scope_readout()['closed'])
            self.assertTrue(candidate.scope_readout()['state_cleared'])
            self.assertEqual(candidate.scope_readout()['all_streams_fenced'], failed is None)

    def test_original_compute_loop_dQ_and_CPU_return_casts_preserved(self):
        old = ast.parse(Path(baseline.__file__).read_text())
        new = ast.parse(Path(candidate.__file__).read_text())
        def backward(tree):
            return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'backward')
        a, b = backward(old), backward(new)
        loop_a = next(n for n in ast.walk(a) if isinstance(n, ast.Try)).body[0]
        loop_b = next(n for n in ast.walk(b) if isinstance(n, ast.Try)).body[0]
        self.assertEqual(ast.dump(loop_a, include_attributes=False), ast.dump(loop_b, include_attributes=False))
        drain = next(n for n in ast.walk(b) if isinstance(n, ast.FunctionDef) and n.name == 'drain')
        text = ast.unparse(drain)
        self.assertLess(text.index('pending[0]'), text.index('event.synchronize()'))
        self.assertLess(text.index('copy_(gradients[0])'), text.index('_enqueue_KV'))
        self.assertLess(text.index('_enqueue_KV'), text.index('pending.pop(0)'))
        self.assertNotIn('.cpu()', text)
        body = ast.unparse(b)
        self.assertLess(body.index('_drain_stream.synchronize()'), body.index('grad_key = grad_key.cpu()'))
        self.assertLess(body.index('grad_value = grad_value.cpu()'), body.index('_return_gradients('))
        self.assertIs(candidate._return_gradients, baseline._return_gradients)
        self.assertIs(candidate._GPUKVFourStreamBackward.forward, baseline._FourStreamBackward.forward)


if __name__ == '__main__':
    unittest.main()
