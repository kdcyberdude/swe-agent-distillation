"""CPU-only real startup, selected-GPU admission, and preserved guard checks."""
import builtins
from contextlib import redirect_stdout
import dis
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
from types import CodeType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import V8_GPU_KV_5090_component_v1 as worker
import launch_ROOT_V8_GPU_KV_5090_v1 as parent


def global_loads(code):
    names = {item.argval for item in dis.get_instructions(code) if item.opname == 'LOAD_GLOBAL'}
    for value in code.co_consts:
        if isinstance(value, CodeType):
            names |= global_loads(value)
    return names


original_import = builtins.__import__


def no_torch(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.'):
        raise AssertionError('CPU fixture must not import Torch')
    return original_import(name, *args, **kwargs)


class Checks(unittest.TestCase):
    def test_complete_function_globals_defaults_and_default_entry(self):
        for module in (worker, parent):
            for value in vars(module).values():
                if inspect.isfunction(value):
                    self.assertEqual(global_loads(value.__code__) - value.__globals__.keys() - vars(builtins).keys(),
                        set(), value.__name__)
        for name in ('memory_snapshot', 'wait_for_owner'):
            self.assertEqual(inspect.signature(getattr(worker, name)), inspect.signature(getattr(worker.ownership, name)))
        self.assertEqual(worker._base_gate.__defaults__, worker.ownership.execution_gate.__defaults__)
        self.assertEqual(inspect.signature(worker.execution_gate).parameters['rank'].default, None)
        with patch('builtins.__import__', no_torch), redirect_stdout(io.StringIO()):
            plan = worker.main([])
        self.assertFalse(plan['runtime_admission'])
        self.assertEqual(plan['resource_request']['physical_gpu_indices'], [5])
        self.assertNotIn('torch', sys.modules)

    def test_actual_main_real_owned_gate_then_stub_worker_no_torch(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / worker.IDENT; output.mkdir()
            owner_path, manifest_path = output / 'parent_owned_v1.json', output / 'manifest.json'
            command = ['/usr/bin/python3', str(Path(worker.__file__).resolve()), '--execute', '--output', str(output),
                '--owner', str(owner_path), '--manifest', str(manifest_path)]
            owner = {'unit': worker.UNIT, 'main_pid': 123000, 'main_start_ticks': 314,
                'invocation_id': 'CPU-fixture-only', 'control_group': '/CPU-fixture-only',
                'cmdline': command, 'allowed_cmdlines': [command]}
            request = {**worker.RESOURCE, 'artifact_root': str(output)}
            manifest = {'id': worker.IDENT, 'unit': worker.UNIT, 'component_contract': worker.CONTRACT,
                'resource_request': request, 'source_sha256': {
                    str(Path(worker.__file__).relative_to(worker.ROOT)): worker.digest(worker.__file__)}}
            worker.new_json(owner_path, owner); worker.new_json(manifest_path, manifest)
            worker.new_json(output / 'parent_admission_v1.json', {'root_authorized_once': True,
                'manifest_sha256': worker.digest(manifest_path), 'all_selected_GPUs_released_before_launch': True})
            state_path = output / 'CPU-only-state.json'
            lease_row = {'id': worker.IDENT, 'unit': worker.UNIT, 'main_pid_at_launch': str(owner['main_pid']),
                **{key: request[key] for key in ('gpu_uuids', 'ports', 'cpu_threads', 'host_ram_peak_gib_estimate',
                    'host_ram_reserve_gib', 'docker_slots', 'timeout_seconds')}}
            worker.new_json(state_path, {'active_lab_jobs': [lease_row]})
            env = {'QAT_LAB_GPU_LEASE': '1', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': '5',
                'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'INVOCATION_ID': owner['invocation_id'],
                'PYTORCH_CUDA_ALLOC_CONF': 'backend:native', 'PYTORCH_ALLOC_CONF': 'backend:native'}
            read_text, read_bytes = Path.read_text, Path.read_bytes
            synthetic = {'/proc/123000/stat': '123000 (CPU fixture) ' + ' '.join(['0'] * 19 + ['314']),
                '/proc/123000/cgroup': '0::/CPU-fixture-only', '/proc/self/cgroup': '0::/CPU-fixture-only',
                '/sys/fs/cgroup/CPU-fixture-only/memory.current': '0',
                '/sys/fs/cgroup/CPU-fixture-only/memory.peak': '0',
                '/sys/fs/cgroup/CPU-fixture-only/memory.max': str(8 * 2**30)}
            def text(path, *args, **kwargs):
                return synthetic[str(path)] if str(path) in synthetic else read_text(path, *args, **kwargs)
            def data(path, *args, **kwargs):
                return ('\0'.join(command) + '\0').encode() if str(path) == '/proc/123000/cmdline' else read_bytes(path, *args, **kwargs)
            def run(loaded, bound, actual_manifest):
                self.assertEqual(loaded, manifest); self.assertEqual(bound, owner)
                self.assertEqual(actual_manifest, manifest_path)
                self.assertEqual(worker.memory_snapshot(bound)['max_bytes'], 8 * 2**30)
                return {'CPU_mocked_only': True}
            with patch.object(worker, 'OUT', output), patch.object(worker, 'STATE', state_path), \
                    patch.dict(worker.os.environ, env, clear=True), patch.object(Path, 'read_text', text), \
                    patch.object(Path, 'read_bytes', data), patch.object(worker, 'run_component', side_effect=run) as actual, \
                    patch('builtins.__import__', no_torch):
                result = worker.main(command[2:]); actual.assert_called_once()
                self.assertTrue(result['CPU_mocked_only']); self.assertTrue((output / 'result.json').exists())
                with patch.dict(worker.os.environ, {'CUDA_VISIBLE_DEVICES': '4'}):
                    with self.assertRaisesRegex(ValueError, 'physical GPU5'):
                        worker.execution_gate(output, owner_path, manifest_path)
                changed = {**lease_row, 'main_pid_at_launch': '123001'}
                state_path.write_text(json.dumps({'active_lab_jobs': [changed]}))
                with self.assertRaisesRegex(ValueError, 'Exact active GPU5 lease'):
                    worker.execution_gate(output, owner_path, manifest_path)
            self.assertNotIn('torch', sys.modules)

    def test_parent_build_native_single_gpu_and_selected_parallel_preflight(self):
        sources = {str(Path(worker.__file__).relative_to(parent.R)): parent.p.sha(Path(worker.__file__))}
        packet = {'CPU_checks_status': 'pass', 'GPU_runtime_actions': 0, 'source_sha256': sources}
        with patch.object(parent.c, 'checked', return_value=packet), patch.object(parent, 'link', return_value={'CPU_mock': True}), \
                patch.object(parent.p, 'sha', side_effect=lambda path: 'CPU-ready' if Path(path) == parent.READY else worker.digest(path)), \
                patch('builtins.__import__', no_torch):
            manifest, entry = parent.build()
        self.assertEqual(entry, ['/usr/bin/python3', str(parent.LEAF), '--execute', '--output', str(parent.O),
            '--owner', str(parent.O / 'parent_owned_v1.json'), '--manifest', str(parent.O / 'manifest.json')])
        for field in ('CUDA_VISIBLE_DEVICES=5', 'PYTORCH_CUDA_ALLOC_CONF=backend:native',
                'PYTORCH_ALLOC_CONF=backend:native', 'CUBLAS_WORKSPACE_CONFIG=:4096:8'):
            self.assertIn(field, manifest['command'])
        self.assertEqual(manifest['resource_request'], {**worker.RESOURCE, 'artifact_root': str(parent.O)})
        self.assertFalse(manifest['optimizer_admission']); self.assertEqual(worker.PORT, None)
        live = {'unit': 'CPU-only-actors', 'gpu_uuids': list(worker.ownership.UUIDS[:5]), 'ports': [8050, 8051, 8040],
            'cpu_threads': 30, 'host_ram_peak_gib_estimate': 164, 'host_ram_reserve_gib': 0}
        scope = parent.live_preflight.__globals__
        ops = SimpleNamespace(show=lambda unit: {'ActiveState': 'inactive' if unit == worker.UNIT else 'active'})
        read_text = Path.read_text
        def text(path, *args, **kwargs):
            return 'MemTotal: 268435456 kB\nMemAvailable: 104857600 kB\n' if str(path) == '/proc/meminfo' else read_text(path, *args, **kwargs)
        def query(argv, **kwargs):
            return worker.ownership.UUIDS[0] + ', 999\n' if '--query-compute-apps=gpu_uuid,pid' in argv else '32000\n'
        with tempfile.TemporaryDirectory() as temporary, patch.dict(scope, {'O': Path(temporary) / 'unused'}), \
                patch.object(parent.p, 'Ops', return_value=ops), patch.object(parent.c, 'load', return_value={'leases': [live]}), \
                patch.object(Path, 'read_text', text), patch.object(parent.parallel.os, 'cpu_count', return_value=48), \
                patch.object(parent.parallel.shutil, 'disk_usage', return_value=SimpleNamespace(free=100 * 2**30)), \
                patch.object(parent.parallel.subprocess, 'check_output', side_effect=query):
            admitted = parent.live_preflight(manifest)
            self.assertEqual(admitted['aggregate_live_CPU'], 32)
            self.assertEqual(admitted['aggregate_live_RAM_GiB'], 172)
            self.assertEqual(admitted['campaign_GPU_indices'], [5])
            with patch.object(parent.parallel.subprocess, 'check_output', return_value=worker.UUIDS[0] + ', 998\n'):
                with self.assertRaisesRegex(RuntimeError, 'already has compute'):
                    parent.live_preflight(manifest)

    def test_saved_negative_evidence_and_unchanged_terminal_guards(self):
        source = Path(worker.__file__).read_text()
        self.assertLess(source.index("save_file(saved[phase]"), source.index("Raw output differs from saved"))
        self.assertLess(source.index("'comparison-before-refusal.json'"), source.index("Strict full signed-zero byte"))
        previous, actual = inspect.getsource(parent.previous.execute), inspect.getsource(parent.execute)
        start, end = '    terminal = p.terminal_owned', '    result'
        self.assertEqual(previous[previous.index(start):previous.index(end, previous.index(start))],
            actual[actual.index(start):actual.index(end, actual.index(start))])


if __name__ == '__main__':
    unittest.main()
