"""Invoke the inherited ownership and memory gates using only mocked CPU state."""
import ast
import builtins
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import FunctionType, ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
_import = builtins.__import__
def cpu_import(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'cupy', 'pynvml', 'cuda'):
        raise AssertionError('GPU/framework import refused by CPU regression: ' + name)
    return _import(name, *args, **kwargs)
with patch('builtins.__import__', side_effect=cpu_import):
    import V8_global8767_profile_component_v2 as global_probe
    import V8_local8767_profile_component_v2 as local_probe
    import launch_V8_global8767_profile_parent_v2 as global_parent
    import launch_V8_local8767_profile_parent_v2 as local_parent

PAIRS = ((global_probe, global_parent, 29818, 29831), (local_probe, local_parent, 29822, 29832))


def original_controls():
    """Compile the actual owner's two stdlib functions without importing Torch."""
    path = LAB / 'adapters/qat_bf16_context32k_backward_v5.py'
    nodes = [node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef)
             and node.name in ('duration_us', 'original_owner_gate')]
    assert len(nodes) == 2
    module = ModuleType('qat_bf16_context32k_backward_v5')
    module.__dict__.update(ROOT=LAB.parent, Path=Path, os=os, re=re, subprocess=subprocess, json=json)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), module.__dict__)
    return module


class NamespaceChecks(unittest.TestCase):
    def setUp(self):
        self.import_guard = patch('builtins.__import__', side_effect=cpu_import)
        self.import_guard.start(); self.addCleanup(self.import_guard.stop)

    def fixture(self, probe):
        manifest = json.loads(probe.CONFIG.read_text())
        invocation = 'a' * 32
        group = f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{probe.UNIT}'
        owner = {'main_pid': 101, 'main_start_ticks': 789, 'invocation_id': invocation, 'control_group': group}
        req = manifest['resource_request']
        row = {**req, 'id': probe.IDENT, 'unit': probe.UNIT, 'main_pid_at_launch': '101'}
        texts = {'/proc/self/cgroup': '0::' + group, '/proc/101/cgroup': '0::' + group,
                 '/proc/101/stat': '101 (mock owner) ' + ' '.join(['0'] * 19 + ['789']),
                 str(LAB / 'orchestration/state.json'): json.dumps({'active_lab_jobs': [row]})}
        directory = Path('/sys/fs/cgroup') / group.lstrip('/')
        texts.update({str(directory / ('memory.' + name)): str(value)
                      for name, value in (('current', 1024), ('peak', 2048), ('max', 8 * 2**30))})
        command = manifest['command']; entry = command.index(str(LAB.parent / 'benchmarks/.venv/bin/torchrun'))
        byte_files = {'/proc/101/cmdline': b'\0'.join(part.encode() for part in command[entry:]) + b'\0',
                      '/proc/101/environ': ('INVOCATION_ID=' + invocation).encode() + b'\0'}
        props = {'ActiveState': 'active', 'MainPID': '101', 'InvocationID': invocation,
                 'ControlGroup': group, 'CPUQuotaPerSecUSec': '2s', 'MemoryMax': str(8 * 2**30),
                 'MemorySwapMax': '0', 'RuntimeMaxUSec': '300s', 'TimeoutStopUSec': '90s',
                 'KillMode': 'control-group', 'Restart': 'no'}
        def systemctl(command, **kwargs):
            self.assertEqual(command[:4], ['systemctl', '--user', 'show', probe.UNIT])
            return SimpleNamespace(stdout='\n'.join(key + '=' + value for key, value in props.items()))
        env = {'QAT_LAB_GPU_LEASE': '1', 'CUDA_VISIBLE_DEVICES': '5', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
               'WORLD_SIZE': '1', 'INVOCATION_ID': invocation}
        return manifest, owner, texts, byte_files, props, systemctl, env

    def invoke_gate(self, probe, mutation=None, legacy=False):
        manifest, owner, texts, byte_files, props, systemctl, env = self.fixture(probe)
        if mutation: mutation(manifest, owner, texts, byte_files, props, env)
        gate = (probe.source_global_profile if probe is global_probe else probe.source_local_profile).execution_gate if legacy else probe.execution_gate
        def read_json(path):
            if Path(path) == probe.OUT / 'parent_admission_v1.json':
                return {'root_authorized_once': True, 'manifest_sha256': 'exact'}
            self.assertEqual(Path(path), probe.OUT / 'parent_owned_v1.json'); return owner
        gate = FunctionType(gate.__code__, {**gate.__globals__, 'preflight': lambda path: (manifest, None),
                            'read_json': read_json, 'digest': lambda path: 'exact', 'OUT': probe.OUT})
        with patch.dict(sys.modules, {'qat_bf16_context32k_backward_v5': original_controls()}), \
             patch.dict(os.environ, env, clear=True), patch.object(Path, 'read_text', lambda path, *a, **k: texts[str(path)]), \
             patch.object(Path, 'read_bytes', lambda path: byte_files[str(path)]), patch.object(Path, 'exists', return_value=True), \
             patch.object(subprocess, 'run', side_effect=systemctl) as calls:
            result = gate(probe.OUT / 'manifest.json')
        self.assertEqual(calls.call_count, 1)
        return result

    def test_original_failure_reproduced_before_runtime(self):
        for probe, _, _, _ in PAIRS:
            with self.subTest(probe=probe.IDENT), self.assertRaisesRegex(NameError, 'require'):
                self.invoke_gate(probe, legacy=True)

    def test_both_execution_gates_invoke_actual_original_owner(self):
        for probe, _, _, _ in PAIRS:
            with self.subTest(probe=probe.IDENT):
                manifest, selection = self.invoke_gate(probe)
                self.assertEqual(manifest['id'], probe.IDENT); self.assertIsNone(selection)
                for name in ('require', 'read_json', 'digest', 'preflight'):
                    self.assertTrue(callable(probe.execution_gate.__globals__[name]))

    def test_execution_refuses_owner_start_invocation_lease_and_gpu6(self):
        mutations = [lambda m, o, t, b, p, e: o.update(main_start_ticks=790),
                     lambda m, o, t, b, p, e: p.update(MainPID='102'),
                     lambda m, o, t, b, p, e: e.update(INVOCATION_ID='b' * 32),
                     lambda m, o, t, b, p, e: t.update({str(LAB / 'orchestration/state.json'): '{"active_lab_jobs": []}'}),
                     lambda m, o, t, b, p, e: e.update(CUDA_VISIBLE_DEVICES='6')]
        for probe, _, _, _ in PAIRS:
            for mutation in mutations:
                with self.subTest(probe=probe.IDENT, mutation=mutation), self.assertRaises(RuntimeError):
                    self.invoke_gate(probe, mutation)

    def test_memory_snapshot_inherits_helpers_and_new_namespace(self):
        for probe, _, _, _ in PAIRS:
            manifest, owner, texts, _, _, _, env = self.fixture(probe)
            with patch.dict(os.environ, env, clear=True), \
                 patch.object(probe.shared, 'read_json', side_effect=lambda path: owner if Path(path) == probe.OUT / 'parent_owned_v1.json' else self.fail('wrong owner path')), \
                 patch.object(Path, 'read_text', lambda path, *a, **k: texts[str(path)]):
                self.assertEqual(probe.memory_snapshot()['peak_bytes'], 2048)
                for value in (8 * 2**30 + 1, -1):
                    directory = Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/')
                    texts[str(directory / 'memory.peak')] = str(value)
                    with self.assertRaises(RuntimeError): probe.memory_snapshot()
                texts[str(directory / 'memory.peak')] = '2048'
                os.environ['INVOCATION_ID'] = 'b' * 32
                with self.assertRaises(RuntimeError): probe.memory_snapshot()
            self.assertIs(probe.memory_snapshot.__globals__['require_memory'], probe.require_memory)
            self.assertEqual(probe.require_memory.__globals__['OUT'], probe.OUT)

    def test_numerical_profiler_contract_and_helpers_unchanged(self):
        for probe, _, old_port, new_port in PAIRS:
            source = probe.source_global_profile if probe is global_probe else probe.source_local_profile
            for name in ('run_component', 'profile_baseline_replay', 'measured', 'byte_compare', 'memory_snapshot', 'require_memory'):
                self.assertIs(getattr(probe, name).__code__, getattr(source, name).__code__)
                self.assertEqual(getattr(probe, name).__defaults__, getattr(source, name).__defaults__)
                self.assertEqual(getattr(probe, name).__closure__, getattr(source, name).__closure__)
            self.assertEqual(probe.CONTRACT, source.CONTRACT)
            self.assertIs(probe.run.__code__, source.run.__code__)
            self.assertIs(probe.run.__globals__['_run'], probe.run_component)
            code = probe.preflight.__code__
            inverse = tuple(old_port if type(value) is int and value == new_port else '--master-port=' + str(old_port)
                            if value == '--master-port=' + str(new_port) else value for value in code.co_consts)
            self.assertEqual(inverse, source.preflight.__code__.co_consts)
            self.assertEqual(code.co_code, source.preflight.__code__.co_code)

    def test_preflight_new_ports_commands_and_gpu6_refusal(self):
        for probe, _, _, new_port in PAIRS:
            config = json.loads(probe.CONFIG.read_text())
            def read_json(path):
                return config if Path(path) == probe.CONFIG else json.loads(Path(path).read_text())
            with patch.object(probe.shared, 'digest', side_effect=lambda path: config['source_sha256'][str(Path(path).relative_to(probe.ROOT))]), \
                 patch.object(probe.shared, 'model_identity'), patch.object(probe.shared, 'read_json', side_effect=read_json):
                self.assertEqual(probe.preflight(probe.CONFIG)[0]['resource_request']['ports'], [new_port])
                config['resource_request']['physical_gpu_indices'] = [6]
                with self.assertRaises(RuntimeError): probe.preflight(probe.CONFIG)

    def test_parent_and_child_default_dry_before_any_live_gate(self):
        for probe, parent, _, _ in PAIRS:
            with patch.object(sys, 'argv', ['child']), patch.object(probe, 'run', side_effect=AssertionError('runtime')), patch('sys.stdout', new_callable=io.StringIO) as output:
                probe.main()
            self.assertTrue(json.loads(output.getvalue())['CPU_dry_only'])
            with patch.object(sys, 'argv', ['parent']), patch.object(parent, 'build', return_value={'id': probe.IDENT, 'resource_request': {}}), \
                 patch.object(parent, 'live_preflight', side_effect=AssertionError('resource')), patch('sys.stdout', new_callable=io.StringIO) as output:
                parent.main()
            self.assertTrue(json.loads(output.getvalue())['CPU_dry_only'])
            self.assertEqual(parent.live_preflight.__globals__['O'], probe.OUT)
            self.assertEqual(parent.build.__defaults__, (None,))

    def test_parent_typed_source_check_refuses_old_and_other_namespace(self):
        for probe, parent, _, _ in PAIRS:
            scope = 'global' if probe is global_probe else 'local'
            packet = {'source_sha256': {'fixture': 'a'}}
            review = {'kind': f'V8_{scope}8767_profile_v2_ROOT_source_check', 'status': 'pass_CPU_source_scope_only',
                      'root_source_second_look': True, 'source_sha256': packet['source_sha256'],
                      'reviewed_packet': {'path': str(parent.PACKET), 'sha256': 'exact'}}
            with patch.object(parent.controls, 'load', side_effect=lambda path: packet if Path(path) == parent.PACKET else review), patch.object(parent.p, 'sha', return_value='exact'):
                parent.root_source_check({'path': '/tmp/fixture', 'sha256': 'exact'})
                review['kind'] = f'V8_{scope}8767_profile_v1_ROOT_source_check'
                with self.assertRaises(RuntimeError): parent.root_source_check({'path': '/tmp/fixture', 'sha256': 'exact'})
                review['kind'] = f"V8_{'local' if scope == 'global' else 'global'}8767_profile_v2_ROOT_source_check"
                with self.assertRaises(RuntimeError): parent.root_source_check({'path': '/tmp/fixture', 'sha256': 'exact'})


if __name__ == '__main__': unittest.main()
