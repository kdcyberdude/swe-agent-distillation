"""Independent CPU facts exercise the actual owner gate; no runtime operations."""
import copy
import json
import os
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import kv_accumulator8767_BCB_component_v1 as component
import launch_kv_accumulator8767_BCB_parent_v1 as parent
import qat_bf16_context32k_backward_v5 as ownership


class PeerOwner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sealed_manifest = parent.build('bc1dd7622f42a26fa43c8107f0fc8db90d25b77065f680021d75584bc62598c0')

    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')
        self.assertFalse(torch.cuda.is_initialized())
        self.manifest = copy.deepcopy(self.sealed_manifest)
        request = self.manifest['resource_request']
        group = f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{component.UNIT}'
        self.owner = {'main_pid': 424242, 'main_start_ticks': 123456,
                      'invocation_id': 'peer-CPU-invocation', 'control_group': group}
        self.props = {'ActiveState': 'active', 'MainPID': '424242',
            'InvocationID': 'peer-CPU-invocation', 'ControlGroup': group,
            'CPUQuotaPerSecUSec': '2s', 'MemoryMax': str(8 * 2**30),
            'MemorySwapMax': '0', 'RuntimeMaxUSec': '5min', 'TimeoutStopUSec': '90s',
            'KillMode': 'control-group', 'Restart': 'no'}
        command = self.manifest['command']
        self.command = command[command.index(str(parent.ROOT / 'benchmarks/.venv/bin/torchrun')):]
        self.lease = {**request, 'id': component.IDENT, 'unit': component.UNIT,
                      'main_pid_at_launch': '424242'}
        self.texts = {'/proc/self/cgroup': '0::' + group,
            '/proc/424242/cgroup': '0::' + group,
            '/proc/424242/stat': '424242 (peer torchrun) ' + ' '.join(['0'] * 19 + ['123456'])}
        test = self

        class CPUPath:
            def __init__(self, value): self.value = str(value)
            def __str__(self): return self.value
            def __truediv__(self, value): return CPUPath(Path(self.value) / value)
            def __eq__(self, value): return self.value == str(value)
            def resolve(self): return CPUPath(Path(self.value).resolve())
            def exists(self): return self.value == str(component.OUT / 'parent_owned_v1.json')
            def read_text(self):
                if self.value.endswith('/grpo_workstation_lab/orchestration/state.json'):
                    return json.dumps({'active_lab_jobs': [test.lease]})
                return test.texts[self.value]
            def read_bytes(self):
                if self.value.endswith('/cmdline'):
                    return b'\0'.join(item.encode() for item in test.command) + b'\0'
                if self.value.endswith('/environ'):
                    return b'INVOCATION_ID=peer-CPU-invocation\0'
                raise AssertionError(self.value)

        self.CPUPath = CPUPath
        self.cpu_systemd = lambda *args, **kwargs: SimpleNamespace(
            stdout='\n'.join(f'{key}={value}' for key, value in self.props.items()))
        self.manifest_path = component.OUT / 'manifest.json'

        def cpu_read_json(path):
            if str(path) == str(component.OUT / 'parent_admission_v1.json'):
                return {'root_authorized_once': True, 'manifest_sha256': 'CPU-facts-only'}
            if str(path) == str(component.OUT / 'parent_owned_v1.json'):
                return self.owner
            raise AssertionError(str(path))

        # Only saved/live fact access is substituted; original owner-gate code executes.
        self.gate = FunctionType(component.execution_gate.__code__,
            {**component.execution_gate.__globals__, 'Path': CPUPath,
             'OUT': CPUPath(component.OUT),
             'preflight': lambda path: (self.manifest, None), 'read_json': cpu_read_json,
             'digest': lambda path: 'CPU-facts-only'})

    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def run_real_entry_to_cuda_sentinel(self):
        with patch.dict(os.environ, {'QAT_LAB_GPU_LEASE': '1', 'CUDA_VISIBLE_DEVICES': '5',
                'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'WORLD_SIZE': '1', 'LOCAL_RANK': '0',
                'INVOCATION_ID': self.owner['invocation_id'], 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}), \
                patch.object(ownership, 'Path', self.CPUPath), \
                patch.object(ownership, 'ROOT', self.CPUPath(parent.ROOT)), \
                patch.object(ownership.subprocess, 'run', side_effect=self.cpu_systemd), \
                patch.object(component, 'execution_gate', self.gate), \
                patch.object(torch.cuda, 'device_count', side_effect=AssertionError('CUDA stop sentinel')):
            component.run_component(self.manifest_path)

    def test_valid_real_generated_entry_reaches_cuda_sentinel(self):
        with self.assertRaisesRegex(AssertionError, 'CUDA stop sentinel'):
            self.run_real_entry_to_cuda_sentinel()
        self.command.insert(0, str(parent.ROOT / 'benchmarks/.venv/bin/python'))
        with self.assertRaisesRegex(AssertionError, 'CUDA stop sentinel'):
            self.run_real_entry_to_cuda_sentinel()

    def test_actual_argv_epoch_resources_and_lease_refuse_before_cuda(self):
        old_command = self.command.copy()
        self.command[self.command.index('--master-port=29809')] = '--master-port=29810'
        with self.assertRaisesRegex(RuntimeError, 'command or environment'):
            self.run_real_entry_to_cuda_sentinel()
        self.command = old_command
        for key, value in (('InvocationID', 'wrong'), ('ControlGroup', '/wrong'),
                ('MainPID', '424243'), ('MemoryMax', str(9 * 2**30)),
                ('MemorySwapMax', '1'), ('CPUQuotaPerSecUSec', '3s'),
                ('RuntimeMaxUSec', '6min'), ('TimeoutStopUSec', '30s'),
                ('KillMode', 'process'), ('Restart', 'always')):
            old_value = self.props[key]
            self.props[key] = value
            with self.subTest(property=key), self.assertRaises(RuntimeError):
                self.run_real_entry_to_cuda_sentinel()
            self.props[key] = old_value
        self.owner['main_start_ticks'] += 1
        with self.assertRaisesRegex(RuntimeError, 'resource bounds'):
            self.run_real_entry_to_cuda_sentinel()
        self.owner['main_start_ticks'] -= 1
        self.lease['gpu_uuids'] = ['GPU-wrong']
        with self.assertRaisesRegex(RuntimeError, 'resource lease'):
            self.run_real_entry_to_cuda_sentinel()

    def test_effective_strict_mode_wrapper_restores_on_normal_and_error(self):
        prior = (torch.are_deterministic_algorithms_enabled(),
                 torch.is_deterministic_algorithms_warn_only_enabled())
        observed = []
        def bounded_inner(path):
            observed.append((torch.are_deterministic_algorithms_enabled(),
                             torch.is_deterministic_algorithms_warn_only_enabled()))
            return 'CPU-only'
        def failing_inner(path):
            bounded_inner(path)
            raise RuntimeError('Injected CPU failure')
        try:
            torch.use_deterministic_algorithms(False, warn_only=True)
            for inner, fails in ((bounded_inner, False), (failing_inner, True)):
                with patch.dict(component.run.__globals__, {'_run': inner}):
                    if fails:
                        with self.assertRaisesRegex(RuntimeError, 'Injected CPU failure'):
                            component.run('CPU-only')
                    else:
                        self.assertEqual(component.run('CPU-only'), 'CPU-only')
                self.assertFalse(torch.are_deterministic_algorithms_enabled())
                self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
            self.assertEqual(observed, [(True, False), (True, False)])
        finally:
            torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])


if __name__ == '__main__': unittest.main()
