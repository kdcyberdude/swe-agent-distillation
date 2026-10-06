"""New stream-device and failed-capture reference checks; no CUDA runtime."""
import contextlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'adapters')]
import torch
import attention_inner_FW_VJP_cuda_graph_v1 as old
import attention_inner_FW_VJP_cuda_graph_v2 as c
import test_attention_inner_FW_VJP_cuda_graph_v1 as author


class Peer(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_same_handle_wrong_device_refuses_before_copy_replay(self):
        instance = c.SingleInnerGraph(enabled=True)
        stream = [SimpleNamespace(device=torch.device('cuda', 5), cuda_stream=11)]
        events = []

        @contextlib.contextmanager
        def device(_):
            yield

        def capture(inputs, args, metadata, size):
            instance._graph = SimpleNamespace(replay=lambda: events.append('replay'),
                reset=lambda: events.append('reset'), pool=lambda: (1, 2))
            instance._key, instance._device = metadata, inputs[0].device
            instance._static = tuple(SimpleNamespace(copy_=lambda _: events.append('copy')) for _ in inputs)
            instance._results = (torch.ones((1, 1), dtype=torch.bfloat16),)

        with patch.object(old.SingleInnerGraph, '_capture', side_effect=capture), \
                patch.object(instance, '_pool_bytes', return_value=0), \
                patch.object(torch.cuda, 'device', side_effect=device), \
                patch.object(torch.cuda, 'current_stream', side_effect=lambda *_: stream[0]), \
                patch.object(torch.cuda, 'synchronize'), \
                patch.object(torch, 'are_deterministic_algorithms_enabled', return_value=True), \
                patch.object(torch, 'is_deterministic_algorithms_warn_only_enabled', return_value=False), \
                patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8'):
            instance.run(*author.headers(), 8192, 0, None, .125)
            before = list(events)
            stream[0] = SimpleNamespace(device=torch.device('cuda', 0), cuda_stream=11)
            with self.assertRaisesRegex(ValueError, 'Different execution stream'):
                instance.run(*author.headers(), 8192, 0, None, .125)
        self.assertEqual(events, before + ['reset'])
        self.assertIsNone(instance._bound_execution_stream)

    def test_original_failed_capture_retains_new_strong_stream_reference(self):
        instance = c.SingleInnerGraph(enabled=True)
        stream = SimpleNamespace(device=torch.device('cuda', 5), cuda_stream=11)

        @contextlib.contextmanager
        def device(_):
            yield

        def failed_capture(*_):
            instance._poisoned = True
            raise RuntimeError('ORIGINAL_CAPTURE_FAILURE_SENTINEL')

        with patch.object(old.SingleInnerGraph, '_capture', side_effect=failed_capture), \
                patch.object(torch.cuda, 'device', side_effect=device), \
                patch.object(torch.cuda, 'current_stream', return_value=stream):
            with self.assertRaisesRegex(RuntimeError, 'ORIGINAL_CAPTURE_FAILURE_SENTINEL'):
                instance._capture(author.headers(), (), (), 0)
        self.assertIs(instance._bound_execution_stream, stream)
        with patch.object(torch.cuda, 'device', side_effect=AssertionError('No failed capture cleanup')):
            with self.assertRaisesRegex(ValueError, 'Failed capture'):
                instance.clear()
        self.assertIs(instance._bound_execution_stream, stream)


if __name__ == '__main__':
    unittest.main()
