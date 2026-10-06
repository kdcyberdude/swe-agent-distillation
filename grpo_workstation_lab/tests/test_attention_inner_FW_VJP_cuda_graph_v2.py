"""One CPU stream-switch boundary reproduction; no CUDA graph or device storage."""
import ast
import contextlib
import copy
import inspect
import os
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import torch
import attention_inner_FW_VJP_cuda_graph_v1 as old
import attention_inner_FW_VJP_cuda_graph_v2 as c
from test_attention_inner_FW_VJP_cuda_graph_v1 import headers


class CPU(unittest.TestCase):
    def test_actual_stream_switch_reproduced_then_refused_before_any_copy_replay_clone(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        device = torch.device('cuda', 5)
        stream_a = SimpleNamespace(device=device, cuda_stream=11)
        stream_b = SimpleNamespace(device=device, cuda_stream=22)
        current = [stream_a]
        @contextlib.contextmanager
        def scope(_): yield
        for cls, expected_replays in ((old.SingleInnerGraph, 2), (c.SingleInnerGraph, 1)):
            events = []; instance = cls(enabled=True)
            class Graph:
                def replay(self): events.append('replay')
                def reset(self): events.append('reset')
                def pool(self): return (1, 2)
            def original_capture(inputs, args, metadata, size):
                instance._graph, instance._key, instance._device = Graph(), metadata, device
                instance._static = tuple(SimpleNamespace(copy_=lambda _: events.append('copy')) for _ in inputs)
                instance._results = (torch.arange(4, dtype=torch.bfloat16).reshape(2, 2),)
            current[0] = stream_a
            with patch.object(old.SingleInnerGraph, '_capture', side_effect=original_capture), \
                    patch.object(instance, '_pool_bytes', return_value=0), \
                    patch.object(torch.cuda, 'device', side_effect=scope), \
                    patch.object(torch.cuda, 'current_stream', side_effect=lambda _: current[0]), \
                    patch.object(torch.cuda, 'synchronize'), \
                    patch.object(torch, 'are_deterministic_algorithms_enabled', return_value=True), \
                    patch.object(torch, 'is_deterministic_algorithms_warn_only_enabled', return_value=False), \
                    patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8'):
                first = instance.run(*headers(), 8192, 0, None, .125)
                if cls is c.SingleInnerGraph: self.assertIs(instance._bound_execution_stream, stream_a)
                events_before = list(events); current[0] = stream_b
                if cls is c.SingleInnerGraph:
                    with self.assertRaisesRegex(ValueError, 'Different execution stream'):
                        instance.run(*headers(), 8192, 0, None, .125)
                    self.assertEqual(events, events_before + ['reset'])
                    self.assertIsNone(instance._bound_execution_stream)
                else: instance.run(*headers(), 8192, 0, None, .125)
                self.assertEqual(events.count('copy'), 4 * expected_replays)
                self.assertEqual(events.count('replay'), expected_replays)
                self.assertTrue(torch.equal(first[0], torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)))
        inverse = copy.deepcopy(c._tree)
        boundary = [node for node in ast.walk(inverse) if isinstance(node, ast.With)
            and ast.unparse(node.items[0].context_expr) == 'torch.cuda.device(query.device)'][0]
        del boundary.body[:2]
        self.assertEqual(ast.dump(inverse, include_attributes=False),
            ast.dump(ast.parse(textwrap.dedent(inspect.getsource(old.SingleInnerGraph.run))), include_attributes=False))
        self.assertFalse(c.ENABLED_BY_DEFAULT)
        self.assertFalse(torch.cuda.is_initialized())

if __name__ == '__main__': unittest.main()
