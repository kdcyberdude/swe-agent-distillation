"""Both outer/inner loader guards bind5090; no CUDA/model imports or calls."""
import ast
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'


class LoaderCheck(unittest.TestCase):
    def test_private_loader_scope_and_internal_binding(self):
        loader = ModuleType('offload_loader_cpu_fixture')
        loader.__dict__.update(os=os, BASE=ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct')
        path = LAB / 'adapters/qat_bf16_world3_offload_policy_v1.py'
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef) and node.name in ('require_loader_scope', 'init_policy'):
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), loader.__dict__)
        previous = ModuleType('long32k_summary_attention_two_arm_world3_5090_replay_v2')
        def require(ok, reason):
            if not ok: raise RuntimeError(reason)
        previous.ROOT, previous.LAB = ROOT, LAB
        previous.frozen = SimpleNamespace(require=require)
        previous.controls = ModuleType('controls'); previous.controls.loader = loader
        previous._scope = {}; previous.preflight = lambda path: path; previous.run = lambda path: path
        source = LAB / 'adapters/long32k_summary_attention_two_arm_world3_5090_replay_v3.py'
        with patch.dict(sys.modules, {previous.__name__: previous}):
            spec = importlib.util.spec_from_file_location(source.stem, source)
            entry = importlib.util.module_from_spec(spec); spec.loader.exec_module(entry)
        self.assertIs(entry.loader.init_policy.__code__, loader.init_policy.__code__)
        self.assertIs(entry.loader.init_policy.__globals__['require_loader_scope'], entry.loader.require_loader_scope)
        self.assertIs(entry.controls.loader, entry.loader)
        self.assertIs(entry.run.__code__, previous.run.__code__)
        self.assertEqual(entry.loader.require_loader_scope.__code__.co_code, loader.require_loader_scope.__code__.co_code)
        environment = {'QAT_LAB_GPU_LEASE': '1', 'CUDA_VISIBLE_DEVICES': '0,1,5',
            'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'WORLD_SIZE': '3'}
        with patch.dict(os.environ, environment): entry.loader.require_loader_scope(loader.BASE)
        for key, value in (('CUDA_VISIBLE_DEVICES', '2,3,4'), ('WORLD_SIZE', '6'), ('QAT_LAB_GPU_LEASE', '0')):
            with patch.dict(os.environ, {**environment, key: value}):
                with self.assertRaisesRegex(RuntimeError, 'three5090'): entry.loader.require_loader_scope(loader.BASE)
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__': unittest.main()
