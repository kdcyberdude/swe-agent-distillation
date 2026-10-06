"""CPU proxies preserve the V1 accepted stream drift and poison refusal."""
import contextlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'adapters')]
import torch
import attention_inner_FW_VJP_cuda_graph_v1 as c
import test_attention_inner_FW_VJP_cuda_graph_v1 as author


class PeerBoundary(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_V1_accepts_cross_stream_same_key_without_dependency(self):
        instance = c.SingleInnerGraph(enabled=True)
        stream = {'current': 'stream_A'}
        events = []
        graph = SimpleNamespace(replay=lambda: events.append(('replay', stream['current'])))

        def capture(inputs, args, metadata, size):
            instance._graph, instance._key, instance._device = graph, metadata, inputs[0].device
            instance._static = tuple(SimpleNamespace(copy_=lambda _: events.append(('copy', stream['current']))) for _ in inputs)
            instance._results = (torch.ones((1, 1), dtype=torch.bfloat16),)

        @contextlib.contextmanager
        def device(_):
            yield

        with patch.object(instance, '_capture', side_effect=capture), \
                patch.object(torch.cuda, 'device', side_effect=device), \
                patch.object(torch.cuda, 'current_stream', side_effect=lambda *_: stream['current']), \
                patch.object(torch.cuda, 'synchronize', side_effect=AssertionError('No serialization exists in V1 run')), \
                patch.object(torch, 'are_deterministic_algorithms_enabled', return_value=True), \
                patch.object(torch, 'is_deterministic_algorithms_warn_only_enabled', return_value=False), \
                patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8'):
            first = instance.run(*author.headers(), 8192, 0, None, .125)
            stream['current'] = 'stream_B'
            second = instance.run(*author.headers(), 8192, 0, None, .125)
        self.assertEqual(events, [('copy', 'stream_A')] * 4 + [('replay', 'stream_A')]
            + [('copy', 'stream_B')] * 4 + [('replay', 'stream_B')])
        self.assertNotEqual(first[0].data_ptr(), second[0].data_ptr())
        self.assertIs(instance._graph, graph)

    def test_failed_capture_retains_references_and_refuses_cleanup(self):
        instance = c.SingleInnerGraph(enabled=True)
        graph, static = object(), (object(),)

        def failed_capture(*_):
            instance._graph, instance._static = graph, static
            instance._poisoned = True
            raise RuntimeError('CPU_CAPTURE_FAILURE_SENTINEL')

        with patch.object(instance, '_capture', side_effect=failed_capture), \
                patch.object(instance, 'clear', side_effect=AssertionError('No guessed failed-capture cleanup')), \
                patch.object(torch.cuda, 'device', side_effect=AssertionError('No CUDA proxy operation')), \
                patch.object(torch, 'are_deterministic_algorithms_enabled', return_value=True), \
                patch.object(torch, 'is_deterministic_algorithms_warn_only_enabled', return_value=False), \
                patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8'):
            with self.assertRaisesRegex(RuntimeError, 'CPU_CAPTURE_FAILURE_SENTINEL'):
                instance.run(*author.headers(), 8192, 0, None, .125)
        self.assertTrue(instance._poisoned)
        self.assertIs(instance._graph, graph)
        self.assertIs(instance._static, static)
        with patch.object(torch.cuda, 'device', side_effect=AssertionError('No guessed cleanup')):
            with self.assertRaisesRegex(ValueError, 'Failed capture'):
                instance.clear()


if __name__ == '__main__':
    unittest.main()
