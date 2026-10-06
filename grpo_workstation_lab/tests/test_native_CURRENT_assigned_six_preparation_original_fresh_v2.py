"""ID2 original fresh namespace and real CPU-validator command bindings."""
import json
from pathlib import Path
import sys
import tempfile
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch
LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import test_native_CURRENT_assigned_six_preparation_original_fresh_v1 as fixtures
import native_CURRENT_assigned_six_preparation_original_fresh_worker_v1 as old_worker
import native_CURRENT_assigned_six_preparation_original_fresh_worker_v2 as worker
import launch_native_CURRENT_assigned_six_preparation_original_fresh_v1 as old_parent
import launch_native_CURRENT_assigned_six_preparation_original_fresh_v2 as parent
import root_close_native_CURRENT_assigned_six_preparation_original_fresh_v1 as old_closure
import root_close_native_CURRENT_assigned_six_preparation_original_fresh_v2 as closure

class CPU(unittest.TestCase):
    def test_code_defaults_original_factory_namespace_and_fresh_ids(self):
        for name in ('run', 'preflight', 'prepare_learner', 'checkpoint_identity', 'restore_mode', 'restore_source_gate'):
            actual, original = getattr(worker, name), getattr(old_worker, name)
            self.assertIs(actual.__code__, original.__code__)
            self.assertEqual(actual.__defaults__, original.__defaults__)
            self.assertEqual(actual.__kwdefaults__, original.__kwdefaults__)
            self.assertIs(actual.__globals__, vars(worker))
        for name, actual in vars(closure).items():
            original = vars(old_closure).get(name)
            if name.startswith('_') or not isinstance(actual, FunctionType) or not isinstance(original, FunctionType): continue
            if original.__globals__ is not vars(old_closure): continue
            self.assertIs(actual.__code__, original.__code__)
            self.assertEqual(actual.__defaults__, original.__defaults__)
            self.assertIs(actual.__globals__, vars(closure))
        self.assertEqual(closure.IDS, {'RESUMNATIVEK6RESTOREV6CURRENTASSIGNEDSIXPREP2': 'candidate'})
        self.assertEqual(parent.RESTORE_IDENT, next(iter(closure.IDS)))
        self.assertEqual(parent.eight.IDENT, worker.current.IDENT)
        self.assertIs(worker.current, parent.current)
        self.assertEqual(parent.PORT, 29856)
        self.assertEqual(parent.PARENT_PACKET, worker.RESTORE_PACKET)
        self.assertEqual(Path(parent.__file__).resolve(), parent.FRESH_SOURCE)
        self.assertEqual(parent.main.__defaults__, old_parent.main.__defaults__)
        self.assertFalse(sys.modules['torch'].cuda.is_initialized())

    def test_actual_inherited_validator_receives_dynamic_pins_and_v2_child(self):
        with tempfile.TemporaryDirectory() as directory:
            packet_path, packet, review, update, manifest = fixtures.fixture(directory)
            update['id'] = worker.current.IDENT
            manifest['CURRENT_update_manifest'] = fixtures.write(Path(directory) / 'update.json', update)
            events = []
            def evidence(actual):
                self.assertEqual(actual['id'], worker.current.IDENT); events.append('earned')
                return {'source_sha256': {**packet['source_sha256'], 'dynamic.json': 'b' * 64}}
            def child(command, **kwargs):
                events.append('original-CPU-validator')
                self.assertIn('import native_CURRENT_assigned_six_preparation_original_fresh_worker_v2 as restore', command[2])
                self.assertNotIn('original_fresh_worker_v1 as restore', command[2])
                self.assertEqual(json.loads(kwargs['input'])['source_sha256']['dynamic.json'], 'b' * 64)
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
                return SimpleNamespace(returncode=0, stdout=json.dumps({'CUDA_initialized': False, 'optimizer_steps': 0}), stderr='')
            with patch.object(parent, 'PARENT_PACKET', packet_path), \
                    patch.object(parent.current, 'assigned_source_gate', side_effect=evidence), \
                    patch.object(parent.subprocess, 'run', side_effect=child):
                value = parent.validate_manifest_without_writing(manifest)
            self.assertEqual(value['optimizer_steps'], 0)
            self.assertEqual(events, ['earned', 'original-CPU-validator'])
        self.assertFalse(sys.modules['torch'].cuda.is_initialized())

if __name__ == '__main__': unittest.main()
