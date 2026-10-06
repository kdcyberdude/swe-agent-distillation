"""Focused CPU source/default/device/completion checks; no CUDA storage."""
import ast
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import torch
import persistent_MLP_input_vjp_megakernel_v5 as b
from test_persistent_MLP_input_vjp_megakernel_v2 import CUDAProxy, CUDAShapedHeader
from qat_bf16_reduction_scope_v1 import full_precision_bf16_reduction


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())

    def test_original_host_device_guards_and_disabled_BF16_math(self):
        self.assertFalse(b.ENABLED_BY_DEFAULT)
        self.assertIs(b._original_host.__code__, b.previous.input_vjp_pair.__code__)
        self.assertIs(b._original_host.__globals__['_persistent_pair'], b._persistent_pair)
        self.assertIs(b._original_host.__globals__['task_layout'], b.task_layout)
        with full_precision_bf16_reduction():
            gate = torch.tensor([[1, -2, 3]], dtype=torch.bfloat16)
            up = torch.tensor([[-4, 5, 6]], dtype=torch.bfloat16)
            gw = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.bfloat16)
            uw = -gw
            result = b.input_vjp_pair(gate, up, gw, uw)
            for actual, expected in zip(result[:3], (gate @ gw, up @ uw, (gate @ gw) + (up @ uw))):
                self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
            self.assertEqual(result[-1], {'persistent_compute_launches': 0, 'mode': 'original_torch'})

    def test_local_pair_source_has_distinct_full_reductions_and_rounds(self):
        tree = ast.parse(b._persistent_pair.src)
        dots = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == 'tl.dot']
        self.assertEqual([tuple(ast.unparse(value) for value in node.args) for node in dots],
            [('gate_left', 'gate_right', 'gate_accumulator'), ('up_left', 'up_right', 'up_accumulator')])
        self.assertTrue(all({kw.arg: ast.unparse(kw.value) for kw in node.keywords} ==
            {'input_precision': "'ieee'", 'out_dtype': 'tl.float32'} for node in dots))
        assignments = {node.targets[0].id: ast.unparse(node.value) for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
        self.assertEqual(assignments['gate'], 'gate_accumulator.to(tl.bfloat16)')
        self.assertEqual(assignments['up'], 'up_accumulator.to(tl.bfloat16)')
        self.assertEqual(assignments['value'], '(gate.to(tl.float32) + up.to(tl.float32)).to(tl.bfloat16)')
        loaded_names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
        self.assertFalse({'Ready', 'POLL_LIMIT', 'polls'} & loaded_names)
        # This cancellation catches an incorrectly combined FP32-before-BF16 sum.
        gate32, up32 = torch.tensor([1.00390625]), torch.tensor([-1.0])
        rounded = gate32.to(torch.bfloat16) + up32.to(torch.bfloat16)
        self.assertFalse(torch.equal(rounded, (gate32 + up32).to(torch.bfloat16)))

    def test_bounded_unique_tile_schedule_and_metadata(self):
        for rows in (1, 575, 1024):
            layout = b.task_layout(rows, 5376)
            self.assertEqual(layout['tasks'], layout['tiles'])
            self.assertFalse(layout['cross_CTA_dependency_polling'])
            self.assertTrue(layout['independent_gate_up_operands'])
            columns = 84
            coordinates = [(ticket // columns, ticket % columns) for ticket in range(layout['tasks'])]
            self.assertEqual(len(set(coordinates)), ((rows + 31) // 32) * columns)
            self.assertEqual(max(row for row, col in coordinates), (rows - 1) // 32)
        for rows in (0, 1025):
            with self.assertRaises(ValueError): b.task_layout(rows, 5376)

    def test_actual_host_proxy_device_cap_and_failed_completion_refusals(self):
        rows = 575; layout = b.task_layout(rows, 5376); workers = min(170, layout['tiles'])
        cuda = CUDAProxy(); events = []; shared = [24576]
        cuda.get_device_properties = lambda _: SimpleNamespace(multi_processor_count=170, shared_memory_per_block_optin=99 * 1024)
        class Kernel:
            def warmup(self, *args, **kwargs):
                events.append(('warmup', cuda.current)); return SimpleNamespace(metadata=SimpleNamespace(shared=shared[0]))
            def __getitem__(self, grid):
                def launch(*args, **kwargs): events.append(('launch', cuda.current))
                return launch
        values = [layout['tasks'] + workers, 0, layout['tiles']]
        control = SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: values))
        fake = SimpleNamespace(bfloat16=torch.bfloat16, int32=torch.int32, cuda=cuda,
            backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_bf16_reduced_precision_reduction=False))),
            empty=lambda *args, **kwargs: object(), zeros=lambda count, **kwargs: control if count == 3 else object())
        g, w = CUDAShapedHeader((rows, 21504)), CUDAShapedHeader((21504, 5376))
        with patch.dict(sys.modules, torch=fake), patch.dict(b._scope, _persistent_pair=Kernel()):
            result = b.input_vjp_pair(g, g, w, w, enabled=True)
            self.assertEqual(events, [('warmup', 5), ('launch', 5)])
            self.assertEqual(cuda.current, 0); self.assertIsNone(result[-1]['dependency_poll_limit'])
            for index, wrong in ((0, values[0] - 1), (1, 2), (2, values[2] - 1)):
                saved = values[index]; values[index] = wrong
                with self.assertRaisesRegex(ValueError, 'dependency/finite/completion'):
                    b.input_vjp_pair(g, g, w, w, enabled=True)
                values[index] = saved; self.assertEqual(cuda.current, 0)
            shared[0] = 100 * 1024; events.clear()
            with self.assertRaisesRegex(ValueError, 'shared memory'): b.input_vjp_pair(g, g, w, w, enabled=True)
            self.assertEqual(events, [('warmup', 5)]); self.assertEqual(cuda.current, 0)


if __name__ == '__main__': unittest.main()
