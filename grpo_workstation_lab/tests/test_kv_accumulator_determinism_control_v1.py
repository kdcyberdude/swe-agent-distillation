"""Strict shared-mode enforcement, restoration and exact prior2053 input reuse."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import torch
import kv_accumulator_determinism_control_v1 as control


class DeterminismTests(unittest.TestCase):
    def test_shared_strict_mode_applies_to_every_backend_and_is_restored(self):
        prior = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
        calls = []
        def measured(backend):
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
            calls.append(backend)
            return (), {}
        def run(_path):
            for backend in ('baseline', 'candidate', 'fallback'):
                _, timing = control.measured(backend)
                self.assertTrue(timing['deterministic_algorithms'])
                self.assertFalse(timing['deterministic_warn_only'])
            raise RuntimeError('test original computation failure')
        try:
            torch.use_deterministic_algorithms(False, warn_only=True)
            with patch.object(control.previous, 'measured', side_effect=measured), patch.object(control, '_run', side_effect=run):
                with self.assertRaisesRegex(RuntimeError, 'test original computation failure'):
                    control.run('CPU_fixture')
            self.assertFalse(torch.are_deterministic_algorithms_enabled())
            self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
            self.assertEqual(calls, ['baseline', 'candidate', 'fallback'])
        finally:
            torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])
        self.assertFalse(torch.cuda.is_initialized())

    def test_exact_actual2053_input_bytes_reused_without_normal_repeat(self):
        torch.set_num_threads(2)
        old = control.shared.read_json(LAB / 'experiments/KVACCUMULATORATTENTION5090V1/rank_2_result.json')
        values, gradient = control.previous.inputs(control.CONTRACT['cases'][0], 32202)
        actual = {label: control.shared.tensor_sha(value) for label, value in zip(('Q', 'K', 'V', 'upstream'), (*values, gradient))}
        self.assertEqual(actual, old['input_sha256'])
        self.assertEqual(len(control.CONTRACT['cases']), 1)
        self.assertEqual(control.CONTRACT['cases'][0]['length'], 2053)
        self.assertFalse(old['fallback']['checks']['dQ']['exact_equal'])
        self.assertTrue(all(old['fallback']['checks'][name]['exact_equal'] for name in ('forward', 'dK', 'dV')))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
