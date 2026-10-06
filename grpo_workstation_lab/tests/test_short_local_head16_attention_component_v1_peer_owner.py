"""Independent CPU checks of the real inherited owner gate on new manifests."""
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
import launch_short_local_head16_attention_component_parent_v1 as parent
import qat_bf16_context32k_backward_v5 as ownership


class PeerOwner(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')
        self.assertFalse(torch.cuda.is_initialized())
        self.manifest = parent.build('SHORTLOCALHEAD16ATTENTIONPEEROWNER', 5, 29822, include_packet=True)
        req, unit = self.manifest['resource_request'], self.manifest['unit']
        group = f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{unit}'
        self.owner = {'main_pid': 424242, 'main_start_ticks': 123456, 'invocation_id': 'peer-invocation',
                      'control_group': group}
        self.props = {'ActiveState': 'active', 'MainPID': '424242', 'InvocationID': 'peer-invocation',
            'ControlGroup': group, 'CPUQuotaPerSecUSec': '2s', 'MemoryMax': str(8 * 2**30),
            'MemorySwapMax': '0', 'RuntimeMaxUSec': '15min', 'TimeoutStopUSec': '30s',
            'KillMode': 'control-group', 'Restart': 'no'}
        command = self.manifest['command']
        entry = command.index(str(parent.ROOT / 'benchmarks/.venv/bin/torchrun'))
        self.command = command[entry:]
        self.row = {**req, 'id': self.manifest['id'], 'unit': unit, 'main_pid_at_launch': '424242'}
        self.texts = {'/proc/self/cgroup': '0::' + group, '/proc/424242/cgroup': '0::' + group,
            '/proc/424242/stat': '424242 (peer torchrun) ' + ' '.join(['0'] * 19 + ['123456'])}
        test = self
        class CPUPath:
            def __init__(self, value): self.value = str(value)
            def __str__(self): return self.value
            def __truediv__(self, value): return CPUPath(Path(self.value) / value)
            def read_text(self):
                if self.value.endswith('/grpo_workstation_lab/orchestration/state.json'):
                    return json.dumps({'active_lab_jobs': [test.row]})
                return test.texts[self.value]
            def read_bytes(self):
                if self.value.endswith('/cmdline'):
                    return b'\0'.join(x.encode() for x in test.command) + b'\0'
                if self.value.endswith('/environ'): return b'INVOCATION_ID=peer-invocation\0'
                raise AssertionError(self.value)
        def systemd_cpu_facts(*args, **kwargs):
            return SimpleNamespace(stdout='\n'.join(f'{k}={v}' for k, v in self.props.items()))
        self.gate = FunctionType(ownership.original_owner_gate.__code__, {**vars(ownership),
            'UNIT': unit, 'RUN_ID': self.manifest['id'], 'Path': CPUPath, 'ROOT': CPUPath(parent.ROOT),
            'subprocess': SimpleNamespace(run=systemd_cpu_facts)})

    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_new_sealed_command_passes_original_gate_without_runtime(self):
        with patch.dict(os.environ, {'INVOCATION_ID': self.owner['invocation_id']}):
            self.gate(self.manifest, self.owner)
            self.command.insert(0, str(parent.ROOT / 'benchmarks/.venv/bin/python'))
            self.gate(self.manifest, self.owner)
        self.assertIn('CUBLAS_WORKSPACE_CONFIG=:4096:8', self.manifest['command'])
        self.assertIn('--nproc-per-node=1', self.command)
        self.assertEqual(self.manifest['resource_request']['physical_gpu_indices'], [5])

    def test_changed_command_epoch_resources_and_uuid_lease_refuse(self):
        with patch.dict(os.environ, {'INVOCATION_ID': self.owner['invocation_id']}):
            original_command = self.command.copy()
            self.command[self.command.index('--master-port=29822')] = '--master-port=29823'
            with self.assertRaisesRegex(RuntimeError, 'command or environment'): self.gate(self.manifest, self.owner)
            self.command = original_command
            changed = {**self.owner, 'main_start_ticks': self.owner['main_start_ticks'] + 1}
            with self.assertRaisesRegex(RuntimeError, 'resource bounds'): self.gate(self.manifest, changed)
            self.props['MemoryMax'] = str(9 * 2**30)
            with self.assertRaisesRegex(RuntimeError, 'resource bounds'): self.gate(self.manifest, self.owner)
            self.props['MemoryMax'] = str(8 * 2**30)
            self.row['gpu_uuids'] = ['GPU-wrong']
            with self.assertRaisesRegex(RuntimeError, 'resource lease'): self.gate(self.manifest, self.owner)


if __name__ == '__main__': unittest.main()
