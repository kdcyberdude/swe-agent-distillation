"""Exact mixed pre-import mapping and actual coordinator protocol; no Torch."""
import ast
import builtins
from contextlib import redirect_stdout
import inspect
import io
from pathlib import Path
import sys
import textwrap
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import V8_mixed_connections_fixed_six_async_v1 as candidate
import test_V8_eight_stream_fixed_six_calibration_v1 as helpers
import test_V8_eight_stream_fixed_six_calibration_v3 as entry_checks


def actual_main_fixture(test):
    tree = ast.parse(textwrap.dedent(inspect.getsource(
        entry_checks.Checks.test_actual_main_execute_real_gate_child_command_and_publish_without_torch)))
    class Bindings(ast.NodeTransformer):
        def visit_Dict(self, node):
            self.generic_visit(node)
            keys = [key.value for key in node.keys if isinstance(key, ast.Constant)]
            if 'QAT_LAB_GPU_LEASE' in keys:
                for key, value in {**candidate.expected_environment(),
                        'PYTORCH_CUDA_ALLOC_CONF': candidate.ALLOC_CONF,
                        'PYTORCH_ALLOC_CONF': candidate.ALLOC_CONF}.items():
                    node.keys.append(ast.Constant(key)); node.values.append(ast.Constant(value))
            if 'physical_index' in keys:
                node.keys.extend([ast.Constant('CUDA_connection_environment_before_Torch'), ast.Constant('connection_arm')])
                node.values.extend([ast.parse('v3.expected_environment(rank)', mode='eval').body, ast.Constant('mixed')])
            return node
        def visit_Constant(self, node):
            if node.value == 'V8_eight_stream_fixed_six_component_result_v3':
                node.value = 'V8_mixed_connections_fixed_six_async_component_result_v1'
            return node
    tree = ast.fix_missing_locations(Bindings().visit(tree))
    namespace = {**vars(entry_checks), 'v3': candidate}
    exec(compile(tree, __file__, 'exec'), namespace)
    namespace[tree.body[0].name](test)


class Checks(unittest.TestCase):
    def test_worker_inverse_and_effective_globals_defaults_child_dry(self):
        tree = candidate.worker_tree()
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == 'V8_mixed_connections_fixed_six_async_rank_result_v1':
                node.value = 'V8_connections_fixed_six_async_rank_result_v1'
        self.assertEqual(ast.dump(tree), ast.dump(candidate.controls.worker_tree()))
        for value in vars(candidate).values():
            if inspect.isfunction(value):
                self.assertFalse(helpers.global_loads(value.__code__) - value.__globals__.keys() - vars(builtins).keys(), value.__name__)
        for name in ('worker', 'execution_gate', 'verify_physical_rank', 'memory_snapshot', 'profile_replay', 'wait_for_owner'):
            actual, old = getattr(candidate, name), getattr(candidate.controls.unchanged, name)
            self.assertEqual(inspect.signature(actual), inspect.signature(old))
            self.assertIs(inspect.unwrap(actual).__globals__, vars(candidate))
        with patch('builtins.__import__', helpers.no_torch), redirect_stdout(io.StringIO()):
            result = candidate.main([])
        self.assertTrue(result['CPU_dry_only']); self.assertFalse(result['runtime_admission'])
        self.assertEqual(result['contract']['compute_connections_by_physical_rank'], [8, 8, 32, 32, 32, 8])
        output = candidate.ROOT / 'grpo_workstation_lab/experiments' / candidate.IDENT
        command = candidate.child_command(output, output / 'parent_owned_v1.json', output / 'manifest.json')
        self.assertEqual(command[8], str(Path(candidate.__file__).resolve()))
        self.assertIn('--master-port=29858', command)
        self.assertNotIn('--arm', command)
        self.assertNotIn('torch', sys.modules)

    def test_admission_precedes_rank_env_mutation_and_all_six_attest(self):
        for rank in range(6):
            env = {**candidate.expected_environment(), 'RANK': str(rank), 'LOCAL_RANK': str(rank), 'WORLD_SIZE': '6'}
            def admitted(*args):
                self.assertEqual(candidate.os.environ['CUDA_DEVICE_MAX_CONNECTIONS'], '8')
                self.assertNotIn('torch', sys.modules)
                self.assertEqual(args[-1], rank)
                return {'checked': True}, {'owned': True}
            with self.subTest(rank=rank), patch.dict(candidate.os.environ, env, clear=True), \
                    patch.object(candidate, '_numeric_gate', admitted), patch('builtins.__import__', helpers.no_torch):
                self.assertEqual(candidate.execution_gate(Path('/x'), Path('/y'), Path('/z'), rank),
                                 ({'checked': True}, {'owned': True}))
                self.assertEqual(candidate.before_torch(), candidate.expected_environment(rank))
        with patch.dict(candidate.os.environ, {**env, 'RANK': '2', 'LOCAL_RANK': '2'}, clear=True), \
                patch.object(candidate, '_numeric_gate', side_effect=ValueError('unadmitted')):
            with self.assertRaisesRegex(ValueError, 'unadmitted'):
                candidate.execution_gate(Path('/x'), Path('/y'), Path('/z'), 2)
            self.assertEqual(candidate.os.environ['CUDA_DEVICE_MAX_CONNECTIONS'], '8')

    def test_invalid_mapping_copy_or_inherited_compute_refuses_before_gate(self):
        base = {**candidate.expected_environment(), 'RANK': '2', 'LOCAL_RANK': '2', 'WORLD_SIZE': '6'}
        for changes in ({'LOCAL_RANK': '3'}, {'WORLD_SIZE': '7'}, {'RANK': '02'},
                        {'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '32'}, {'CUDA_DEVICE_MAX_CONNECTIONS': '32'}):
            with self.subTest(changes=changes), patch.dict(candidate.os.environ, {**base, **changes}, clear=True), \
                    patch.object(candidate, '_numeric_gate', side_effect=AssertionError('gate must not execute')):
                with self.assertRaises(ValueError): candidate.execution_gate(Path('/x'), Path('/y'), Path('/z'), 2)
        with patch.dict(candidate.os.environ, {}, clear=True), patch.object(candidate, '_numeric_gate', side_effect=AssertionError('gate')):
            with self.assertRaises(ValueError): candidate.execution_gate(Path('/x'), Path('/y'), Path('/z'))
        with patch.dict(sys.modules, {'torch': object()}), patch.dict(candidate.os.environ, candidate.expected_environment(), clear=True):
            with self.assertRaises(ValueError): candidate.execution_gate(Path('/x'), Path('/y'), Path('/z'))

    def test_actual_main_owned_gate_and_child_mapping_publication_without_Torch(self):
        actual_main_fixture(self)

    def test_actual_main_rejects_one_child_wrong_map(self):
        create = candidate.new_json
        def changed(path, row):
            if path.name == 'rank-3.json':
                row = {**row, 'CUDA_connection_environment_before_Torch': candidate.expected_environment(0)}
            return create(path, row)
        with patch.object(candidate, 'new_json', changed):
            with self.assertRaisesRegex(ValueError, 'Every admitted physical rank'): actual_main_fixture(self)


if __name__ == '__main__':
    unittest.main()
