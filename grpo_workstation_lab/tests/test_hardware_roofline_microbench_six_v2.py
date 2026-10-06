import ast
import builtins
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / 'adapters'))
import hardware_roofline_microbench_v2 as leaf
import hardware_roofline_microbench_six_v2 as six


class ContiguousRHSCPUChecks(unittest.TestCase):
    def test_leaf_inverse_only_allocation_and_RHS_changed(self):
        tree = copy.deepcopy(leaf._measure_tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'weight':
                node.value.args[0] = ast.parse('(n,k)', mode='eval').body
            if isinstance(node, ast.Call) and ast.unparse(node.func) == 'torch.mm':
                node.args[1] = ast.parse('weight.t()', mode='eval').body
        self.assertEqual(ast.dump(tree), ast.dump(leaf._original_measure))

    def test_actual_operand_shape_and_stride_plan(self):
        plan = leaf.plan()
        self.assertEqual(plan['BF16_RHS_stride'], '[N,1]')
        allocation = next(node for node in ast.walk(leaf._measure_tree) if isinstance(node, ast.Assign)
            and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'weight')
        self.assertEqual(ast.unparse(allocation.value.args[0]), '(k, n)')
        call = next(node for node in ast.walk(leaf._measure_tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == 'torch.mm')
        self.assertEqual(ast.unparse(call.args[1]), 'weight')
        self.assertEqual(leaf.GEMM_SHAPES, leaf.previous.GEMM_SHAPES)
        self.assertEqual(leaf.COPY_BYTES, leaf.previous.COPY_BYTES)

    def test_six_timing_core_and_binding_unchanged(self):
        tree = copy.deepcopy(six._measure_tree)
        original_timed = next(node for node in ast.walk(leaf._measure_tree) if isinstance(node, ast.FunctionDef) and node.name == 'timed')
        changed = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == 'timed')
        changed.body = copy.deepcopy(original_timed.body)
        self.assertEqual(ast.dump(tree), ast.dump(leaf._measure_tree))
        self.assertIs(six._scope['measure'].__globals__['synchronized_timed'], six.synchronized_timed)
        self.assertIs(six.original, leaf)
        self.assertEqual(six.main.__globals__['__file__'], six.__file__)

    def test_dry_both_entries_without_Torch_or_child(self):
        ordinary = builtins.__import__
        def blocked(name, *args, **kwargs):
            if name == 'torch' or name.startswith('torch.'):
                raise AssertionError('CPU-dry attempted Torch import')
            return ordinary(name, *args, **kwargs)
        with patch('builtins.__import__', blocked), patch.object(six.subprocess, 'run',
                side_effect=AssertionError('CPU-dry attempted child')), patch('builtins.print'):
            one, coordinated = leaf.main([]), six.main([])
        self.assertTrue(one['BF16_RHS_is_contiguous'])
        self.assertTrue(coordinated['BF16_RHS_is_contiguous'])
        self.assertFalse(one['execute'])
        self.assertFalse(coordinated['execute'])


if __name__ == '__main__':
    unittest.main()
