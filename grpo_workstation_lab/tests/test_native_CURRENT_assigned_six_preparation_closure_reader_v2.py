"""Only actual successor globals/routes/defaults; no repeated numeric fixtures."""
from pathlib import Path
import sys
from types import FunctionType
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import root_close_native_CURRENT_assigned_six_preparation_cycle_v1 as old_close
import root_close_native_CURRENT_assigned_six_preparation_cycle_v2 as close
import root_verify_actual_native_CURRENT_assigned_six_preparation_cycle_v1 as old_reader
import root_verify_actual_native_CURRENT_assigned_six_preparation_cycle_v2 as reader


class CPU(unittest.TestCase):
    def test_actual_function_code_defaults_and_namespace(self):
        self.assertNotIn('torch', sys.modules)
        for module, original in ((close, old_close), (reader, old_reader)):
            for name, prior in vars(original).items():
                if not isinstance(prior, FunctionType) or prior.__globals__ is not vars(original): continue
                actual = vars(module)[name]
                self.assertEqual(actual.__code__.co_code, prior.__code__.co_code)
                self.assertEqual(actual.__code__.co_names, prior.__code__.co_names)
                expected = tuple('ROOT_actual_native_CURRENT_assigned_six_preparation_cycle_qualification_v2'
                    if value == 'ROOT_actual_native_CURRENT_assigned_six_preparation_cycle_qualification_v1'
                    else value for value in prior.__code__.co_consts)
                self.assertEqual(actual.__code__.co_consts, expected)
                self.assertEqual(actual.__defaults__, prior.__defaults__)
                self.assertEqual(actual.__kwdefaults__, prior.__kwdefaults__)
                self.assertIs(actual.__globals__, vars(module))
        self.assertIs(close.closed_ready_gate.__code__, old_close.closed_ready_gate.__code__)
        self.assertEqual(close.closed_ready_gate.__defaults__, old_close.closed_ready_gate.__defaults__)
        self.assertEqual(close.closed_ready_gate.__globals__['IDENT'], 'RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP2')
        self.assertIs(close.closed_ready_gate.__globals__['checked'], close.checked)
        self.assertIs(close.assigned, reader.assigned)
        self.assertEqual(close.IDENTITIES, {'RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP2': 'candidate'})
        self.assertEqual(reader._candidate_close, Path(close.__file__))
        self.assertEqual(reader._candidate_fresh.name, 'root_close_native_CURRENT_assigned_six_preparation_original_fresh_v2.py')

    def test_actual_dry_main_and_old_namespace_refusal(self):
        with patch.object(close, 'execute') as execute:
            result = close.main(['--artifact', str(LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP2')])
            self.assertFalse(result['qualification_claimed']); execute.assert_not_called()
            with self.assertRaises(RuntimeError):
                close.main(['--artifact', str(LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP1')])
        with patch.object(reader, 'verify') as verify:
            result = reader.main([])
            self.assertFalse(result['qualification_claimed']); verify.assert_not_called()


if __name__ == '__main__': unittest.main()
