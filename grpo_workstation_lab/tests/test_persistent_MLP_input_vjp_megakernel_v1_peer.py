"""CPU proxy admission and exact installed warmup boundary; no GPU compile."""
import ast
from contextlib import ExitStack
import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import torch
import persistent_MLP_input_vjp_megakernel_v1 as c
from qat_bf16_reduction_scope_v1 import full_precision_bf16_reduction
from triton.runtime.jit import JITFunction


class Operand:
    dtype = torch.bfloat16
    ndim = 2
    requires_grad = False
    def __init__(self, shape, device='cuda:5'): self.shape, self.device = shape, torch.device(device)
    def is_contiguous(self): return True


class Counter:
    def __init__(self, counts): self.counts = counts
    def cpu(self): return self
    def tolist(self): return self.counts


class JITProxy:
    def __init__(self, events, shared): self.events, self.shared = events, shared
    def warmup(self, *args, **kwargs):
        self.events.append(('warmup', 0))
        return SimpleNamespace(metadata=SimpleNamespace(shared=self.shared))
    def __getitem__(self, grid):
        self.events.append(('compute_launch_selected', 0))
        return lambda *args, **kwargs: self.events.append(('compute_launch', 0))


def proxies(events, shared=32768):
    layout = c.task_layout(1, 5376); workers = min(128, layout['tiles'])
    stack = ExitStack()
    stack.enter_context(full_precision_bf16_reduction())
    stack.enter_context(patch.object(c, '_persistent_pair', JITProxy(events, shared)))
    stack.enter_context(patch.object(torch.cuda, 'get_device_capability', return_value=(12, 0)))
    stack.enter_context(patch.object(torch.cuda, 'get_device_properties', return_value=SimpleNamespace(
        multi_processor_count=128, shared_memory_per_block_optin=101376)))
    stack.enter_context(patch.object(torch.cuda, 'current_device', return_value=0))
    stack.enter_context(patch.object(torch, 'empty', side_effect=lambda *a, **k: events.append(('allocate', k['device'].index)) or object()))
    stack.enter_context(patch.object(torch, 'zeros', side_effect=lambda n, **k:
        events.append(('zero', k['device'].index)) or (Counter([layout['tasks'] + workers, 0, layout['tiles']]) if n == 3 else object())))
    return stack


def invoke():
    gradient = Operand((1, 21504)); weight = Operand((21504, 5376))
    return c.input_vjp_pair(gradient, gradient, weight, weight, enabled=True)


class Peer(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())
    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_preserved_actual_cross_current_device_API_admission_gap(self):
        events = []
        with proxies(events):
            result = invoke()
        self.assertEqual(result[-1]['persistent_compute_launches'], 1)
        self.assertIn(('allocate', 5), events)
        self.assertIn(('warmup', 0), events)
        self.assertIn(('compute_launch', 0), events)
        # This is an expected source-finding reproduction, never a GPU proof.
        source = inspect.getsource(c.input_vjp_pair)
        self.assertNotIn('torch.cuda.device(', source)
        self.assertNotIn('torch.cuda.current_device(', source)

    def test_compiled_shared_cap_rejects_before_persistent_compute(self):
        events = []
        with proxies(events, shared=c.MAX_SHARED_BYTES + 1):
            with self.assertRaisesRegex(ValueError, 'compiled shared memory'): invoke()
        self.assertIn(('warmup', 0), events)
        self.assertFalse(any(name.startswith('compute') for name, _ in events))
        self.assertTrue(any(name == 'allocate' for name, _ in events))

    def test_actual_installed_warmup_branch_contains_no_launch(self):
        tree = ast.parse(inspect.getsource(JITFunction.run).lstrip())
        gates = [node for node in ast.walk(tree) if isinstance(node, ast.If) and ast.unparse(node.test) == 'not warmup']
        self.assertEqual(len(gates), 1)
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'run']
        self.assertEqual(len(calls), 1)
        self.assertIn(calls[0], list(ast.walk(gates[0])))

    def test_tail_partition_tickets_and_nonfinite_timeout_no_unpublished_read(self):
        src = ast.parse(c._persistent_pair.src)
        addbranch = next(node for node in ast.walk(src) if isinstance(node, ast.If) and ast.unparse(node.test) == 'ready == 2')
        failed = ast.unparse(ast.Module(body=addbranch.orelse, type_ignores=[]))
        self.assertNotIn('GateDX', failed); self.assertNotIn('UpDX', failed)
        self.assertIn("tl.store(SumDX + offsets, float('nan'), output_mask)", failed)
        for m in (1, 575, 1024):
            self.assertEqual(c.task_layout(m, 5376)['tasks'], 3 * ((m + 31) // 32) * 84)
        self.assertLess(c.task_layout(1024, 5376)['workspace_bytes'], 32 * 2**20)


if __name__ == '__main__': unittest.main()
