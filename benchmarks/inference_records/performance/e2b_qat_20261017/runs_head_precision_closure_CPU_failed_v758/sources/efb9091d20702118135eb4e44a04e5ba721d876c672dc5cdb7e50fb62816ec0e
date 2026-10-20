"""Check independent audit rejection paths using actual CPU tensors."""
import argparse
import copy
import json
from pathlib import Path
import unittest

import torch

from inference_adk_qat_head_precision import score
from inference_adk_qat_head_precision_close import errors


class IndependentErrors(unittest.TestCase):
    def setUp(self):
        self.reference = torch.arange(32, dtype=torch.float64).reshape(2, 16) / 32
        self.actual = self.reference.float()

    def test_exact_and_tolerance_boundary(self):
        exact = errors(self.reference, self.actual, score(self.reference, self.actual))
        self.assertTrue(exact['FP32_tolerance_passed'])
        for shift, expected in [(2**-19, True), (2**-16, False)]:
            actual = self.actual + shift
            self.assertEqual(errors(self.reference, actual, score(self.reference, actual))['FP32_tolerance_passed'], expected)

    def test_incorrect_metrics_rejected(self):
        reported = score(self.reference, self.actual)
        reported['max_absolute_error'] = 1.
        with self.assertRaises(AssertionError):
            errors(self.reference, self.actual, reported)

    def test_duplicate_outliers_rejected(self):
        reported = score(self.reference, self.actual)
        reported['largest_errors'][1] = copy.deepcopy(reported['largest_errors'][0])
        with self.assertRaises(AssertionError):
            errors(self.reference, self.actual, reported)

    def test_missing_columns_and_nonfinite_rejected(self):
        reported = score(self.reference, self.actual)
        with self.assertRaises(AssertionError):
            errors(self.reference, self.actual[:, :-1], reported)
        self.actual[0, 0] = float('nan')
        with self.assertRaises(AssertionError):
            errors(self.reference, self.actual, reported)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(IndependentErrors))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'completion.json').write_text(json.dumps(dict(passed=result.wasSuccessful(),
        tests=result.testsRun, errors=len(result.errors), failures=len(result.failures), GPU_initialized=False)) + '\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
