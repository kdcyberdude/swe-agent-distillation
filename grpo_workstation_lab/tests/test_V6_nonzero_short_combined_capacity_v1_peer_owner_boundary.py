"""Reproduce the sealed owner-command incompatibility without runtime actions."""
import ast
import os
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import qat_bf16_context32k_backward_v5 as ownership
import V6_nonzero_short_combined_capacity_worker_v1 as worker


class SealedCoordinatorOwnerBoundary(unittest.TestCase):
    def test_actual_inherited_gate_refuses_coordinator_command_before_cuda(self):
        self.assertFalse(torch.cuda.is_initialized())
        tree = ast.unparse(worker._owned_tree)
        self.assertIn('ownership.original_owner_gate.__code__', tree)
        unit = 'CPU_fixture_capacity.service'
        group = f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{unit}'
        owner = {'main_pid': 424242, 'invocation_id': 'CPU_fixture_only', 'control_group': group}
        props = {'ActiveState': 'active', 'MainPID': str(owner['main_pid']),
            'InvocationID': owner['invocation_id'], 'ControlGroup': group}
        coordinator = [str(ROOT / 'benchmarks/.venv/bin/python'),
            str(LAB / 'orchestration/launch_V6_nonzero_short_combined_capacity_parent_v1.py'),
            '--coordinator', '--manifest', 'CPU_fixture_manifest.json']
        manifest = {'command': ['/usr/bin/env', 'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5', *coordinator],
            'coordinator_command': coordinator}
        gate = FunctionType(ownership.original_owner_gate.__code__,
            {**ownership.__dict__, 'UNIT': unit, 'RUN_ID': 'CPU_fixture'})
        with patch.object(ownership.subprocess, 'run', return_value=SimpleNamespace(
                stdout='\n'.join(f'{key}={value}' for key, value in props.items()))), \
            patch.object(Path, 'read_text', return_value='0::' + group), \
            patch.dict(os.environ, {'INVOCATION_ID': owner['invocation_id']}), \
            patch.object(torch.cuda, 'set_device') as cuda:
            with self.assertRaisesRegex(ValueError, 'torchrun.*not in list'):
                gate(manifest, owner)
            cuda.assert_not_called()
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
