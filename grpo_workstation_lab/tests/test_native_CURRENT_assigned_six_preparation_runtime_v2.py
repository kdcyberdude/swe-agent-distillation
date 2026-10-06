"""ID2 namespace/defaults/dispatch checks only; no Torch or live operations."""
import json
from pathlib import Path
import sys
import tempfile
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch
LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import native_CURRENT_assigned_six_preparation_runtime_v1 as old
import native_CURRENT_assigned_six_preparation_runtime_v2 as runtime
import native_CURRENT_assigned_six_preparation_update_v2 as entry

class CPU(unittest.TestCase):
    def test_exact_numeric_functions_defaults_and_effective_globals(self):
        self.assertEqual(runtime.IDENT, 'RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP2')
        self.assertEqual(runtime.SUPPORT_MODULE, 'native_CURRENT_assigned_six_preparation_parent_support_v3')
        self.assertEqual(runtime.ASSIGNED_PACKET.name, 'native_CURRENT_assigned_six_preparation_parent_v2_CPU_preparation.json')
        for name in ('ready_gate', 'assigned_source_gate', 'configure_worker', 'run', 'run_assigned_writer', 'parent_cpu_ready'):
            original, actual = getattr(old, name), getattr(runtime, name)
            self.assertIs(actual.__code__, original.__code__)
            self.assertEqual(actual.__defaults__, original.__defaults__)
            self.assertEqual(actual.__kwdefaults__, original.__kwdefaults__)
            self.assertIs(actual.__globals__, vars(runtime))
        for name, original in vars(old.CurrentRuntime).items():
            if not isinstance(original, FunctionType): continue
            actual = getattr(runtime.CurrentRuntime, name)
            self.assertIs(actual.__code__, original.__code__)
            self.assertEqual(actual.__defaults__, original.__defaults__)
            self.assertEqual(actual.__kwdefaults__, original.__kwdefaults__)
            self.assertIs(actual.__globals__, vars(runtime))
        self.assertIs(runtime.run.__globals__['CurrentRuntime'], runtime.CurrentRuntime)
        self.assertIs(runtime.gate.source_gate, runtime.assigned_source_gate)
        self.assertIs(entry._main.__globals__['run'], entry.run)
        self.assertNotIn('torch', sys.modules)

    def test_actual_entry_routes_writer_to_v2_and_whole_long_to_original(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'rollouts.json'
            path.write_text(json.dumps([{'segments': [{'input_ids': [0] * 8768}]}]))
            with patch.object(runtime, 'run_assigned_writer', return_value='ID2-writer') as writer:
                dry = entry.main(['--assigned-writer', '--manifest', str(path), '--rank', '5'])
                self.assertFalse(dry['Torch_imported']); writer.assert_not_called()
                self.assertEqual(entry.main(['--assigned-writer', '--execute', '--manifest', str(path), '--rank', '5']), 'ID2-writer')
                writer.assert_called_once_with(path.resolve(), 5)
            args = SimpleNamespace(rollouts=path, controlled_arm='candidate', execute=True, preflight=False)
            with patch.object(entry.original, 'run', return_value='whole-original'), \
                    patch.object(runtime, 'assigned_source_gate') as proof, patch.object(runtime, 'configure_worker') as configure:
                self.assertEqual(entry.run(args), 'whole-original')
                proof.assert_not_called(); configure.assert_not_called()
        self.assertNotIn('torch', sys.modules)

    def test_failed_actual_proof_before_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs, manifest = Path(directory) / 'rollouts.json', Path(directory) / 'manifest.json'
            inputs.write_text(json.dumps([{'segments': [{'input_ids': [0, 1]}]}]))
            manifest.write_text(json.dumps({'id': runtime.IDENT}))
            args = SimpleNamespace(rollouts=inputs, controlled_arm='candidate', execute=True, preflight=False, runtime_manifest=manifest)
            with patch.object(runtime.gate, 'before_torch'), \
                    patch.object(runtime, 'assigned_source_gate', side_effect=ValueError('actual proof missing')), \
                    patch.object(runtime, 'configure_worker') as configure, patch.object(runtime, 'run') as run:
                with self.assertRaisesRegex(ValueError, 'proof missing'): entry.run(args)
                configure.assert_not_called(); run.assert_not_called()
        self.assertNotIn('torch', sys.modules)

if __name__ == '__main__': unittest.main()
