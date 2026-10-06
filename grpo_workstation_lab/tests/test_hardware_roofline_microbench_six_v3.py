import ast
import builtins
import copy
import dis
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / 'adapters'))
import hardware_roofline_microbench_six_v2 as failed
import hardware_roofline_microbench_six_v3 as fixed


def global_loads(code):
    result = {x.argval for x in dis.get_instructions(code) if x.opname == 'LOAD_GLOBAL'}
    for value in code.co_consts:
        if isinstance(value, types.CodeType):
            result.update(global_loads(value))
    return result


class EffectiveNamespaceCPUChecks(unittest.TestCase):
    def test_preserved_failure_and_all_compiled_core_globals_present(self):
        for module in (failed, fixed):
            function = module._scope['measure']
            missing = global_loads(function.__code__) - function.__globals__.keys() - set(dir(builtins))
            if module is failed:
                self.assertIn('os', missing)
            else:
                self.assertEqual(missing, set())
                self.assertIs(function.__globals__['os'], os)
                self.assertIs(function.__globals__['synchronized_timed'], fixed.synchronized_timed)

    def test_real_preTorch_ENV_guards(self):
        ordinary = builtins.__import__
        def blocked(name, *args, **kwargs):
            if name == 'torch' or name.startswith('torch.'):
                raise AssertionError('Precondition attempted Torch import')
            return ordinary(name, *args, **kwargs)
        with patch('builtins.__import__', blocked):
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError):
                    fixed._scope['measure'](5)
            with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '5'}, clear=True):
                with self.assertRaises(ValueError):
                    fixed._scope['measure'](5)

    def test_inverse_only_namespace_and_report_kinds_changed(self):
        tree = copy.deepcopy(fixed._tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == '_scope':
                node.value = ast.parse("{**vars(original), 'synchronized_timed': synchronized_timed}", mode='eval').body
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in (
                    'hardware_roofline_microbench_six_v3', 'hardware_roofline_microbench_six_worker_v3',
                    'hardware_roofline_microbench_six_complete_v3'):
                node.value = node.value[:-1] + '2'
        self.assertEqual(ast.dump(tree), ast.dump(failed._tree))

    def test_both_dry_entries_and_child_path(self):
        with patch('builtins.print'), patch.object(fixed.subprocess, 'run', side_effect=AssertionError('Child launch')):
            result = fixed.main([])
        self.assertTrue(result['BF16_RHS_is_contiguous'])
        self.assertFalse(result['execute'])
        self.assertEqual(fixed.main.__globals__['__file__'], fixed.__file__)


if __name__ == '__main__':
    unittest.main()
