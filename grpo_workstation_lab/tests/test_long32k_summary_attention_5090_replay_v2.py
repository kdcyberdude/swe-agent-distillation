"""Stdlib-only identity/binding checks; no model import or runtime admission."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import FunctionType, ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'


def functions(path, scope, names):
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)


def load(path, replacements):
    with patch.dict(sys.modules, replacements):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def require(ok, message):
    if not ok: raise RuntimeError(message)


class FocusedChecks(unittest.TestCase):
    def test_real_rank_identity_functions_rebound_to5090(self):
        identity = ModuleType('identity_cpu_fixture')
        hardware = json.loads((LAB / 'inventory/hardware.json').read_text())['gpus']
        identity.EXPECTED_GPUS = tuple((row['pci_bus_id'].lower(), row['uuid']) for row in hardware[:6])
        identity.canonical_pci_bus_id = lambda value: value.lower()
        functions(LAB / 'adapters/qat_load_probe.py', identity.__dict__,
            {'assert_rank_gpu_identity', 'verify_rank_gpu'})
        frozen = ModuleType('long32k_summary_attention_two_arm_world3_replay_v1')
        frozen.ROOT, frozen.LAB, frozen.require = ROOT, LAB, require
        frozen.controls = SimpleNamespace(identities=identity)
        frozen.Path = Path
        functions(LAB / 'adapters/long32k_summary_attention_two_arm_world3_replay_v1.py',
            frozen.__dict__, {'preflight', 'run'})
        entry = load(LAB / 'adapters/long32k_summary_attention_two_arm_world3_5090_replay_v2.py',
            {frozen.__name__: frozen, 'long32k_summary_replay_binding_v2': ModuleType('binding')})
        self.assertIs(entry.run.__code__, frozen.run.__code__)
        self.assertEqual(entry.preflight.__code__.co_code, frozen.preflight.__code__.co_code)
        self.assertEqual(entry.verify_rank_gpu.__globals__['EXPECTED_GPUS'], entry.EXPECTED_GPUS)
        self.assertIs(entry.verify_rank_gpu.__globals__['assert_rank_gpu_identity'], entry.assert_rank_gpu_identity)
        for rank, physical in enumerate((0, 1, 5)):
            row = hardware[physical]
            self.assertEqual(entry.assert_rank_gpu_identity(rank, row['pci_bus_id'], row['uuid'])['uuid'], row['uuid'])
        with self.assertRaises(RuntimeError):
            entry.assert_rank_gpu_identity(0, hardware[2]['pci_bus_id'], hardware[2]['uuid'])
        self.assertNotIn('torch', sys.modules)

    def test_episode128_rebind_preserves_checks_and_missing_summary_fails(self):
        import hashlib
        import math
        frozen = ModuleType('long32k_summary_replay_binding_v1')
        frozen.__dict__.update(ROOT=ROOT, LAB=LAB, require=require, hashlib=hashlib,
            math=math, json=json, Path=Path, sha=lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest())
        functions(LAB / 'adapters/long32k_summary_replay_binding_v1.py', frozen.__dict__, {'freeze', 'validate'})
        episode = ModuleType('long32k_summary_episode_entry_v2')
        episode.previous = ModuleType('old_episode'); episode.__file__ = str(LAB / 'adapters/long32k_summary_episode_entry_v2.py')
        binder = load(LAB / 'adapters/long32k_summary_replay_binding_v2.py',
            {frozen.__name__: frozen, episode.__name__: episode})
        self.assertEqual(binder.freeze.__code__.co_code, frozen.freeze.__code__.co_code)
        self.assertIs(binder.validate.__code__, frozen.validate.__code__)
        self.assertIn(128, binder.freeze.__code__.co_consts)
        self.assertNotIn(64, binder.freeze.__code__.co_consts)
        self.assertIs(binder.validate.__globals__['freeze'], binder.freeze)
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            output = Path(directory) / 'evidence.json'
            binder.freeze.__globals__['DIRECTORY'] = Path(directory) / 'absent'
            with self.assertRaises(FileNotFoundError): binder.freeze(output)
            self.assertFalse(output.exists())

    def test_synthetic_evidence_rejected_without_freeze_or_cuda(self):
        import hashlib
        frozen = ModuleType('long32k_summary_replay_binding_v1')
        frozen.__dict__.update(ROOT=ROOT, LAB=LAB, require=require, Path=Path, json=json,
            sha=lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest())
        functions(LAB / 'adapters/long32k_summary_replay_binding_v1.py', frozen.__dict__, {'freeze', 'validate'})
        episode = ModuleType('long32k_summary_episode_entry_v2'); episode.previous = ModuleType('old_episode')
        binder = load(LAB / 'adapters/long32k_summary_replay_binding_v2.py',
            {frozen.__name__: frozen, episode.__name__: episode})
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            path = Path(directory) / 'synthetic.json'
            path.write_text(json.dumps({'kind': 'long32k_summary_actual_postcompaction_replay_evidence_v1',
                'synthetic': True, 'validation_only': True, 'optimizer_admission': False}))
            digest = binder.sha(path)
            with self.assertRaisesRegex(RuntimeError, 'Standalone actual validation'):
                binder.validate({'path': str(path), 'sha256': digest}, {str(path.relative_to(ROOT)): digest})
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__': unittest.main()
