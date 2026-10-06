"""Original numeric scope surrounds V1 unchanged, then restores on both exits."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import exact_prefix_factory25_zero_step_benchmark_v2 as candidate


class PrecisionScope(unittest.TestCase):
    def test_enforces_original_numeric_scope_and_restores_after_success(self):
        original = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        try:
            def run(*args, **kwargs):
                self.assertFalse(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
                return {'optimizer_steps': 0}
            with patch.object(candidate.previous, 'run', side_effect=run) as previous:
                self.assertEqual(candidate.run('policy', root_scope=True), {'optimizer_steps': 0})
                previous.assert_called_once_with('policy', root_scope=True)
            self.assertTrue(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
            self.assertIs(candidate.prepare, candidate.previous.prepare)
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original
        self.assertFalse(torch.cuda.is_initialized())

    def test_scope_restores_flag_when_original_model_error_propagates(self):
        original = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        try:
            with patch.object(candidate.previous, 'run', side_effect=RuntimeError('actual model failure')):
                with self.assertRaisesRegex(RuntimeError, 'actual model failure'): candidate.run()
            self.assertTrue(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
