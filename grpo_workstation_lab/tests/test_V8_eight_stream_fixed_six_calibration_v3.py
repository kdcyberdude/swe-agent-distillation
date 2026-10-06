"""CPU execute-path regression for defaults lost by a rebuilt coordinator gate."""
import builtins
from contextlib import redirect_stdout
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ADAPTERS = Path(__file__).resolve().parents[1] / 'adapters'
sys.path.insert(0, str(ADAPTERS))
import V8_eight_stream_fixed_six_calibration_v3 as v3
import V8_eight_stream_fixed_six_calibration_v2 as v2
import test_V8_eight_stream_fixed_six_calibration_v1 as old_tests


class Checks(unittest.TestCase):
    def test_only_defaults_and_namespace_literals_change(self):
        source = Path(v3.__file__).read_text().replace('V8EIGHTSTREAMSIX8767V3', 'V8EIGHTSTREAMSIX8767V2')
        source = source.replace('grpo-lab-v8eightstreamsix8767v3.service', 'grpo-lab-v8eightstreamsix8767v2.service')
        for name in ('rank_result', 'CPU_plan', 'component_result'):
            source = source.replace('V8_eight_stream_fixed_six_' + name + '_v3',
                'V8_eight_stream_fixed_six_' + name + '_v2')
        source = source.replace("globals()[_name] = FunctionType(getattr(original, _name).__code__, globals(),\n"
            "        argdefs=getattr(original, _name).__defaults__)",
            "globals()[_name] = FunctionType(getattr(original, _name).__code__, globals())")
        self.assertEqual(source, Path(v2.__file__).read_text())
        for name in ('memory_snapshot', 'execution_gate', 'child_command', 'wait_for_owner', 'main'):
            actual, original = getattr(v3, name), getattr(v3.original, name)
            self.assertEqual(inspect.signature(actual), inspect.signature(original), name)
            self.assertEqual(actual.__defaults__, original.__defaults__, name)
            self.assertIs(actual.__globals__, vars(v3))
        self.assertEqual(inspect.signature(v3.execution_gate).parameters['rank'].default, None)

    def test_all_effective_globals_and_default_entry(self):
        for value in vars(v3).values():
            if inspect.isfunction(value):
                missing = old_tests.global_loads(value.__code__) - value.__globals__.keys() - vars(builtins).keys()
                self.assertEqual(missing, set(), value.__name__)
        with patch('builtins.__import__', old_tests.no_torch), redirect_stdout(io.StringIO()):
            result = v3.main([])
        self.assertEqual(result['id'], 'V8EIGHTSTREAMSIX8767V3')
        self.assertEqual(result['kind'], 'V8_eight_stream_fixed_six_CPU_plan_v3')

    def test_actual_main_execute_real_gate_child_command_and_publish_without_torch(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / v3.IDENT
            output.mkdir()
            owner_path, manifest_path = output / 'parent_owned_v1.json', output / 'manifest.json'
            command = ['/usr/bin/python3', str(Path(v3.__file__).resolve()), '--execute', '--output', str(output),
                '--owner', str(owner_path), '--manifest', str(manifest_path), '--port', str(v3.PORT)]
            owner = {'unit': v3.UNIT, 'main_pid': 123000, 'main_start_ticks': 314,
                'invocation_id': 'CPU-fixture-only', 'control_group': '/CPU-fixture-only',
                'cmdline': command, 'allowed_cmdlines': [command]}
            manifest = {'id': v3.IDENT, 'unit': v3.UNIT, 'component_contract': v3.CONTRACT,
                'resource_request': {**v3.RESOURCE, 'artifact_root': str(output), 'gpu_uuids': list(v3.UUIDS)},
                'source_sha256': {str(Path(v3.__file__).relative_to(v3.ROOT)): v3.digest(v3.__file__)}}
            v3.new_json(owner_path, owner)
            v3.new_json(manifest_path, manifest)
            v3.new_json(output / 'parent_admission_v1.json', {'root_authorized_once': True,
                'manifest_sha256': v3.digest(manifest_path), 'all_selected_GPUs_released_before_launch': True})
            env = {'QAT_LAB_GPU_LEASE': '1', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
                'CUDA_VISIBLE_DEVICES': '0,1,2,3,4,5', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                'INVOCATION_ID': owner['invocation_id']}
            read_text, read_bytes = Path.read_text, Path.read_bytes
            synthetic = {'/proc/123000/stat': '123000 (CPU fixture) ' + ' '.join(['0'] * 19 + ['314']),
                '/proc/123000/cgroup': '0::/CPU-fixture-only', '/proc/self/cgroup': '0::/CPU-fixture-only',
                '/sys/fs/cgroup/CPU-fixture-only/memory.current': '0',
                '/sys/fs/cgroup/CPU-fixture-only/memory.peak': '0',
                '/sys/fs/cgroup/CPU-fixture-only/memory.max': str(64 * 2**30)}
            def text(path, *args, **kwargs):
                return synthetic[str(path)] if str(path) in synthetic else read_text(path, *args, **kwargs)
            def data(path):
                return ('\0'.join(command) + '\0').encode() if str(path) == '/proc/123000/cmdline' else read_bytes(path)
            def child(argv, *, env, check):
                self.assertEqual(argv, v3.child_command(output, owner_path, manifest_path))
                self.assertEqual(argv[8], str(Path(v3.__file__).resolve()))
                self.assertIn('--worker', argv)
                self.assertTrue(check)
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0,1,2,3,4,5')
                for rank in range(6):
                    v3.new_json(output / f'rank-{rank}.json', {'physical_index': rank,
                        'worker_pid': 100 + rank, 'worker_start_ticks': 200 + rank, 'strict_component_pass': True,
                        'manifest_sha256': v3.digest(manifest_path), 'invocation_id': owner['invocation_id']})
                return SimpleNamespace(returncode=0)
            with patch.dict(v3.os.environ, env, clear=True), patch.object(Path, 'read_text', text), \
                    patch.object(Path, 'read_bytes', data), patch.object(v3.shutil, 'disk_usage', return_value=SimpleNamespace(free=40 * 2**30)), \
                    patch.object(v3.subprocess, 'run', side_effect=child) as run, patch('builtins.__import__', old_tests.no_torch):
                result = v3.main(command[2:])
            run.assert_called_once()
            self.assertEqual(result['kind'], 'V8_eight_stream_fixed_six_component_result_v3')
            self.assertTrue((output / 'coordinator-started.json').exists())
            self.assertTrue((output / 'result.json').exists())
            self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    unittest.main()
