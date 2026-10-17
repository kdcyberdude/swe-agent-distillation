"""Numerical gate regressions for represented native GELU captures."""
import hashlib
import json
import tempfile
from pathlib import Path
import unittest
import torch
import screen


class Tests(unittest.TestCase):
    def represented(self):
        # The original mode6 rounds GELU before up multiplication. Native
        # compiled code rounds only the final product; this input distinguishes it.
        x = torch.tensor([[-3., .69921875]], dtype=torch.bfloat16)
        native = torch.tensor([[-.0025482177734375]], dtype=torch.bfloat16)
        staged = torch.tensor([[-.002532958984375]], dtype=torch.bfloat16)
        return x, native, staged

    def test_unrounded_native_product_passes_and_old_staged_product_fails_bits(self):
        x, native, staged = self.represented()
        self.assertTrue(screen.compare(native, native, x)['passed'])
        result = screen.compare(staged, native, x)
        self.assertLess(result['relative_l2'], .01)
        self.assertEqual(result['native_BF16_mismatches'], 1)
        self.assertFalse(result['passed'])

    def test_equal_native_bits_do_not_override_independent_reference_failure(self):
        x, native, _ = self.represented()
        wrong = native * 2
        result = screen.compare(wrong, wrong, x)
        self.assertEqual(result['native_BF16_mismatches'], 0)
        self.assertFalse(result['passed'])

    def test_nonfinite_candidate_and_changed_precision_are_rejected(self):
        x, native, _ = self.represented()
        self.assertFalse(screen.compare(native * float('nan'), native, x)['passed'])
        with self.assertRaisesRegex(ValueError, 'BF16'):
            screen.compare(native.float(), native, x)

    def test_widened_thresholds_and_wrong_gpu_fail_before_tensor_or_device_work(self):
        base = dict(schema='e2b-two-compiled-gelu/v51', uuid=screen.UUID, source=str(screen.SOURCE),
            numerical_policy=screen.POLICY,relative_l2_limit=.01, max_rounding_excess_over_rms_limit=.1, native_BF16_bits_required=True)
        for change in (dict(relative_l2_limit=.1), dict(max_rounding_excess_over_rms_limit=1.),dict(numerical_policy='absolute-error/v46'),
            dict(native_BF16_bits_required=False), dict(uuid='GPU-de4ab831-1ea8-9d1b-1077-336952bb134c')):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'spec.json'; path.write_text(json.dumps(base | change))
                with self.assertRaises(ValueError):
                    screen.validate(path, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__': unittest.main()
