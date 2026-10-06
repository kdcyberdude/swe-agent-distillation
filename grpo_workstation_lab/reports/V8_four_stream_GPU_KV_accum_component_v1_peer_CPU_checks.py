"""Independent tiny-CPU backward return and enqueue-failure lifetime fixtures."""
from contextlib import nullcontext
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import torch
import gemma_V8_four_stream_GPU_KV_accum_component_v1 as candidate


class PeerCPU(unittest.TestCase):
    def exercise(self, fail_value_add=False):
        q = torch.ones((1, 32, 1, 2), dtype=torch.bfloat16)
        k = torch.ones((1, 4, 1, 2), dtype=torch.bfloat16)
        value = torch.ones_like(k)
        context = SimpleNamespace(saved_tensors=(q, k, value), window=None, scaling=1)
        output_gradient = torch.ones((1, 1, 32, 2), dtype=torch.bfloat16)
        observations, references, waits = [], [], []
        class Stream:
            def __init__(self, index): self.cuda_stream = self.index = index
            def wait_stream(self, producer): waits.append((self.index, producer))
            def synchronize(self):
                observations.append((self.index, all(ref() is not None for ref in references)))
        class Event:
            def record(self, stream): self.stream = stream
            def synchronize(self): pass
        streams = iter(Stream(i) for i in range(5))
        producer = object()
        original_add, original_enqueue = torch.Tensor.add_, candidate._enqueue_KV
        additions = []
        def add(tensor, other, *args, **kwargs):
            additions.append(id(tensor))
            if fail_value_add and len(additions) == 2:
                raise RuntimeError('peer second KV add failure')
            return original_add(tensor, other, *args, **kwargs)
        def enqueue(grad_key, grad_value, gradients, bounds):
            pending = inspect.currentframe().f_back.f_locals['pending']
            front = pending[0]
            self.assertIs(front[3][4], gradients)
            self.assertEqual(front[2], bounds)
            references[:] = [weakref.ref(t) for t in (*front[3][:4], *gradients)]
            result = original_enqueue(grad_key, grad_value, gradients, bounds)
            self.assertIs(pending[0], front)
            return result
        # Synthetic differentiable CPU attend; no assertion about original CUDA math.
        def attend(q, k, value, *args):
            return (q.float() + k.sum() * 0 + value.sum() * 0).to(q.dtype)
        with (patch.object(torch.cuda, 'Stream', side_effect=lambda **kwargs: next(streams)),
                patch.object(torch.cuda, 'current_stream', return_value=producer),
                patch.object(torch.cuda, 'stream', return_value=nullcontext()),
                patch.object(torch.cuda, 'Event', Event),
                patch.object(torch.Tensor, 'record_stream', return_value=None),
                patch.object(torch.Tensor, 'add_', add),
                patch.object(candidate, '_enqueue_KV', enqueue),
                patch.object(candidate.kernel, '_attend', attend)):
            if fail_value_add:
                with self.assertRaisesRegex(RuntimeError, 'peer second KV add failure'):
                    with candidate.stream_scope('cpu-fixture', enabled=True):
                        candidate._GPUKVFourStreamBackward.backward(context, output_gradient)
            else:
                with candidate.stream_scope('cpu-fixture', enabled=True):
                    result = candidate._GPUKVFourStreamBackward.backward(context, output_gradient)
                self.assertEqual(len(result), 10)
                self.assertEqual([tuple(t.shape) for t in result[:3]], [tuple(q.shape), tuple(k.shape), tuple(value.shape)])
                self.assertTrue(all(t.dtype == torch.bfloat16 and t.device.type == 'cpu' for t in result[:3]))
                self.assertEqual(result[3:], (None,) * 7)
                self.assertEqual(candidate.backward_readout()['calls'], 8)
                self.assertEqual(candidate.backward_readout()['drained_calls'], 8)
        self.assertEqual(sorted(index for index, _ in waits), list(range(5)))
        self.assertTrue(all(actual is producer for _, actual in waits))
        self.assertIsNone(candidate._streams)
        self.assertIsNone(candidate._drain_stream)
        self.assertTrue(candidate.scope_readout()['all_streams_fenced'])
        self.assertFalse(torch.cuda.is_initialized())
        if fail_value_add:
            # The backward error handler fences all five with the unpopped packet alive.
            self.assertEqual(sorted(index for index, _ in observations[:5]), list(range(5)))
            self.assertTrue(all(alive for _, alive in observations[:5]))
            self.assertEqual(len(additions), 2)

    def test_actual_backward_return_arity_shapes_dtype_and_producer_waits(self):
        self.exercise()

    def test_second_KV_add_failure_retains_packet_until_every_fence(self):
        self.exercise(True)


if __name__ == '__main__': unittest.main(verbosity=2)
