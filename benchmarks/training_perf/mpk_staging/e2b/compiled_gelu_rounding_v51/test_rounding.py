"""Distinguish output representation error from erroneous arithmetic."""
import unittest
import torch
import screen


class Tests(unittest.TestCase):
    def sparse(self):
        gate_up = torch.zeros((1, 12288), dtype=torch.bfloat16)
        gate_up[0, 650] = 6.84375
        gate_up[0, 6144 + 650] = 10.25
        native = torch.zeros((1, 6144), dtype=torch.bfloat16)
        native[0, 650] = 70.
        return gate_up, native

    def test_unavoidable_bf16_floor_does_not_reject_native_output(self):
        gate_up, native = self.sparse()
        result = screen.compare(native, native, gate_up)
        self.assertGreater(result['max_error_over_reference_rms'], .1)
        self.assertEqual(result['rounding_excess_max_error_over_reference_rms'], 0.)
        self.assertLess(result['relative_l2'], .01)
        self.assertTrue(result['passed'])

    def test_floor_does_not_hide_independent_arithmetic_outlier(self):
        gate_up, native = self.sparse()
        native[0, 650] = 70.5
        result = screen.compare(native, native, gate_up)
        self.assertEqual(result['native_BF16_mismatches'], 0)
        self.assertLess(result['relative_l2'], .01)
        self.assertGreater(result['rounding_excess_max_error_over_reference_rms'], .1)
        self.assertFalse(result['passed'])


if __name__ == '__main__':
    unittest.main()
