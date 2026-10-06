"""Cold-process declaration/global/real coordinator fixtures; no Torch or GPU."""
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
import V8_connections_fixed_six_async_v1 as candidate
import test_V8_eight_stream_fixed_six_calibration_v1 as helpers
import test_V8_eight_stream_fixed_six_calibration_v3 as entry_checks


def connection_env(value):
    return {'CUDA_DEVICE_MAX_CONNECTIONS': str(value), 'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '8'}


def actual_main_fixture(test):
    # Reuse the exact working live-gate fixture, changing only its new command,
    # environment/result attestation metadata and namespace assertion.
    tree = ast.parse(textwrap.dedent(inspect.getsource(
        entry_checks.Checks.test_actual_main_execute_real_gate_child_command_and_publish_without_torch)))
    class Bindings(ast.NodeTransformer):
        def visit_Assign(self, node):
            self.generic_visit(node)
            if any(isinstance(target, ast.Name) and target.id == 'command' for target in node.targets):
                return [node, *ast.parse("command += ['--arm', 'thirtytwo', '--expected-connections', '32']").body]
            return node
        def visit_Dict(self, node):
            self.generic_visit(node)
            keys = [key.value for key in node.keys if isinstance(key, ast.Constant)]
            if 'QAT_LAB_GPU_LEASE' in keys:
                for key, value in {**connection_env(32), 'PYTORCH_CUDA_ALLOC_CONF': candidate.ALLOC_CONF,
                                   'PYTORCH_ALLOC_CONF': candidate.ALLOC_CONF}.items():
                    node.keys.append(ast.Constant(key)); node.values.append(ast.Constant(value))
            if 'physical_index' in keys:
                node.keys.extend([ast.Constant('CUDA_connection_environment_before_Torch'), ast.Constant('connection_arm')])
                node.values.extend([ast.parse('connection_env(32)', mode='eval').body, ast.Constant('thirtytwo')])
            return node
        def visit_Constant(self, node):
            if node.value == 'V8_eight_stream_fixed_six_component_result_v3':
                node.value = 'V8_connections_fixed_six_async_component_result_v1'
            return node
    tree = ast.fix_missing_locations(Bindings().visit(tree))
    namespace = {**vars(entry_checks), 'v3': candidate, 'connection_env': connection_env}
    exec(compile(tree, __file__, 'exec'), namespace)
    namespace[tree.body[0].name](test)


class Checks(unittest.TestCase):
    def test_inverse_worker_tree_only_preimport_attestation_and_labels(self):
        tree = candidate.worker_tree()
        class Undo(ast.NodeTransformer):
            def visit_Assign(self, node):
                if any(isinstance(target, ast.Name) and target.id == 'connection_environment' for target in node.targets):
                    return None
                return self.generic_visit(node)
            def visit_Dict(self, node):
                self.generic_visit(node)
                remove = [i for i, key in enumerate(node.keys) if isinstance(key, ast.Constant)
                          and key.value in ('CUDA_connection_environment_before_Torch', 'connection_arm')]
                for i in reversed(remove): del node.keys[i]; del node.values[i]
                return node
            def visit_Constant(self, node):
                if node.value == 'V8_connections_fixed_six_async_rank_result_v1':
                    node.value = 'V8_thirtytwo_stream_fixed_six_async_rank_result_v1'
                return node
        self.assertEqual(ast.dump(Undo().visit(tree)), ast.dump(candidate.unchanged.worker_tree()))
        for name in ('ORDER', 'CASES'):
            self.assertEqual(getattr(candidate, name), getattr(candidate.unchanged, name))
        self.assertEqual({key: value for key, value in candidate.RESOURCE.items() if key != 'ports'},
                         {key: value for key, value in candidate.unchanged.RESOURCE.items() if key != 'ports'})
        self.assertEqual(candidate.CONTRACT['diagnostic_torch_reserved_bytes'], 12 * candidate.GIB)

    def test_actual_globals_defaults_dry_and_all_fixed_job_commands(self):
        for value in vars(candidate).values():
            if inspect.isfunction(value):
                self.assertFalse(helpers.global_loads(value.__code__) - value.__globals__.keys() - vars(builtins).keys(), value.__name__)
        for name in ('worker', 'execution_gate', 'verify_physical_rank', 'memory_snapshot', 'profile_replay', 'wait_for_owner'):
            actual = getattr(candidate, name); old = getattr(candidate.unchanged, name)
            self.assertEqual(inspect.signature(actual), inspect.signature(old))
            self.assertIs(inspect.unwrap(actual).__globals__, vars(candidate))
        with patch('builtins.__import__', helpers.no_torch), redirect_stdout(io.StringIO()):
            result = candidate.main([])
        self.assertTrue(result['CPU_dry_only'])
        self.assertFalse(result['runtime_admission'])
        self.assertEqual(set(result['fixed_cold_process_jobs']), set(candidate.ARMS))
        for arm, (_, expected, port) in candidate.ARMS.items():
            candidate.configure(arm, expected)
            self.assertEqual(candidate.RESOURCE['ports'], [port])
            with patch.dict(candidate.os.environ, connection_env(expected), clear=True):
                self.assertEqual(candidate.before_torch(), connection_env(expected))
            output = candidate.ROOT / 'grpo_workstation_lab/experiments' / candidate.IDENT
            command = candidate.child_command(output, output / 'parent_owned_v1.json', output / 'manifest.json')
            self.assertEqual(command[8], str(Path(candidate.__file__).resolve()))
            self.assertEqual(command[-4:], ['--arm', arm, '--expected-connections', str(expected)])
            self.assertIn('--master-port=' + str(port), command)
        self.assertEqual(len({spec[0] for spec in candidate.ARMS.values()}), 3)
        self.assertNotIn('torch', sys.modules)

    def test_execute_missing_invalid_or_conflicting_connections_refuses_before_metadata_Torch(self):
        candidate.configure('thirtytwo', 32)
        for env in ({}, {'CUDA_DEVICE_MAX_CONNECTIONS': '32'}, connection_env(8),
                    {'CUDA_DEVICE_MAX_CONNECTIONS': '32', 'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '32'}):
            with self.subTest(env=env), patch.dict(candidate.os.environ, env, clear=True), \
                    patch.object(Path, 'read_text', side_effect=AssertionError('metadata must not be read')), \
                    patch('builtins.__import__', helpers.no_torch):
                with self.assertRaisesRegex(ValueError, 'COPYconnections8'):
                    candidate.main(['--execute', '--arm', 'thirtytwo', '--expected-connections', '32'])
                with self.assertRaisesRegex(ValueError, 'COPYconnections8'):
                    candidate.worker(Path('/not-used'), Path('/not-used'), Path('/not-used'))
        with patch('builtins.__import__', helpers.no_torch):
            for argv in (['--execute'], ['--execute', '--arm', 'eight_before', '--expected-connections', '32']):
                with self.assertRaisesRegex(ValueError, 'matching8/32'): candidate.main(argv)
        self.assertNotIn('torch', sys.modules)

    def test_real_main_owned_gate_child_metadata_publish_no_Torch(self):
        candidate.configure('thirtytwo', 32)
        actual_main_fixture(self)

    def test_coordinator_rejects_one_child_connection_mismatch(self):
        candidate.configure('thirtytwo', 32)
        create = candidate.new_json
        def changed(path, row):
            if path.name == 'rank-3.json':
                row = {**row, 'CUDA_connection_environment_before_Torch': connection_env(8)}
            return create(path, row)
        with patch.object(candidate, 'new_json', changed):
            with self.assertRaisesRegex(ValueError, 'Every fresh child'): actual_main_fixture(self)


if __name__ == '__main__':
    unittest.main()
