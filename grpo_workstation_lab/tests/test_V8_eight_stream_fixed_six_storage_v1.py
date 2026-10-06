"""CPU thread/execute fixtures for the untimed-only observer successor."""
from contextlib import contextmanager, redirect_stdout
import ast
import builtins
import inspect
import io
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ADAPTERS = Path(__file__).resolve().parents[1] / 'adapters'
sys.path.insert(0, str(ADAPTERS))
import V8_eight_stream_fixed_six_storage_v1 as storage
import test_V8_eight_stream_fixed_six_calibration_v1 as old
import test_V8_eight_stream_fixed_six_calibration_v3 as startup


class Checks(unittest.TestCase):
    def test_actual_startup_gate_defaults_child_entry_and_metadata_publish(self):
        with patch.object(startup, 'v3', storage):
            # Reuse the complete real coordinator execute fixture; only its result-kind expectation changes.
            tree = ast.parse(inspect.getsource(startup.Checks.test_actual_main_execute_real_gate_child_command_and_publish_without_torch).strip())
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and node.value == 'V8_eight_stream_fixed_six_component_result_v3':
                    node.value = 'V8_eight_stream_fixed_six_storage_result_v1'
                elif isinstance(node, ast.Dict) and any(isinstance(key, ast.Constant) and key.value == 'strict_component_pass' for key in node.keys):
                    node.keys.append(ast.Constant('storage_observation_complete')); node.values.append(ast.Constant(True))
            namespace = dict(vars(startup))
            exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), namespace)
            namespace['test_actual_main_execute_real_gate_child_command_and_publish_without_torch'](self)
        for name in ('execution_gate', 'wait_for_owner', 'memory_snapshot', 'child_command'):
            value = getattr(storage, name)
            self.assertEqual(inspect.signature(value), inspect.signature(getattr(storage.predecessor, name)))
            self.assertIs(value.__globals__, vars(storage))
        with patch('builtins.__import__', old.no_torch), redirect_stdout(io.StringIO()):
            plan = storage.main([])
        self.assertFalse(plan['speed_claim'])

    def test_caller_thread_observer_and_policy_hook_restore_on_success_and_failure(self):
        class Tensor:
            shape, device, dtype = (1, 2), 'cuda:0', 'bfloat16'
            def untyped_storage(self): return SimpleNamespace(data_ptr=lambda: 77, nbytes=lambda: 64)
            def stride(self): return (2, 1)
            def storage_offset(self): return 1
        state = {'enabled': True}
        @contextmanager
        def policy(enabled):
            previous = state['enabled']; state['enabled'] = enabled
            try: yield
            finally: state['enabled'] = previous
        filename = str(ADAPTERS / 'synthetic_storage_thread_fixture.py')
        scope = {}
        exec(compile('def backward(pending):\n def drain():\n  pass\n drain()\n', filename, 'exec'), scope)
        torch = SimpleNamespace(Tensor=Tensor, autograd=SimpleNamespace(
            is_multithreading_enabled=lambda: state['enabled'], set_multithreading_enabled=policy))
        backend = SimpleNamespace(__file__=filename)
        prior_hook = sys.getprofile()
        with storage.pending_storage_observer(torch, backend, 4) as missing:
            thread = threading.Thread(target=scope['backward'], args=([Tensor()] * 4,))
            thread.start(); thread.join()
            self.assertFalse(missing['observed'])  # Real noncaller Python thread reproduces V3 hook limitation.
        caller = threading.get_ident()
        def measured(*args):
            self.assertFalse(state['enabled'])
            self.assertEqual(threading.get_ident(), caller)
            scope['backward']([Tensor()] * 4)
            return ('synthetic-output',), {'peak_allocated_bytes': 64, 'peak_reserved_bytes': 64,
                'backward_wall_seconds': 999, 'forward_wall_seconds': 999}
        actual, snapshot, peak = storage.storage_call(torch, SimpleNamespace(measured=measured), backend, 4, {}, [], None, None)
        self.assertEqual(actual, ('synthetic-output',))
        self.assertTrue(snapshot['observed'])
        self.assertEqual(snapshot['distinct_observed_CUDA_storage_nbytes'], 64)
        self.assertEqual(set(peak), {'peak_allocated_bytes', 'peak_reserved_bytes'})
        self.assertTrue(state['enabled'])
        self.assertIs(sys.getprofile(), prior_hook)
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            storage.storage_call(torch, SimpleNamespace(measured=lambda *args: (_ for _ in ()).throw(RuntimeError('fixture'))),
                backend, 4, {}, [], None, None)
        self.assertTrue(state['enabled'])
        self.assertIs(sys.getprofile(), prior_hook)

    def test_globals_reference_and_no_new_speed_or_profiler_path(self):
        for value in vars(storage).values():
            if inspect.isfunction(value):
                self.assertEqual(old.global_loads(value.__code__) - value.__globals__.keys() - vars(builtins).keys(), set())
        source = Path(storage.__file__).read_text()
        self.assertNotIn('torch.profiler', source)
        self.assertNotIn('save_file', source)
        self.assertIn('del discarded_timing', source)
        self.assertEqual(storage.CONTRACT['timed_calls_per_case'], 0)
        self.assertEqual(storage.CONTRACT['untimed_storage_calls_per_case_per_mode'], 1)
        self.assertEqual(storage.RESOURCE['timeout_seconds'], 300)
        self.assertEqual(storage.CLOSED_SHA, 'd7feb18e483ab49fb8fba530e89deaf29b5a69daec08716f8da9d6ed92045118')


if __name__ == '__main__':
    unittest.main()
