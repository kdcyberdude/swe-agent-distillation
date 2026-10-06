import builtins
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).parents[1] / 'adapters' / 'hardware_roofline_microbench_v1.py'
spec = importlib.util.spec_from_file_location('hardware_roofline_microbench_v1', SOURCE)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class CPUPreparationChecks(unittest.TestCase):
    def no_torch(self, name, *args, **kwargs):
        if name == 'torch' or name.startswith('torch.'):
            raise AssertionError('CPU-only path attempted a Torch import')
        return self.original_import(name, *args, **kwargs)

    def setUp(self):
        self.original_import = builtins.__import__

    def test_default_dry_needs_no_Torch_or_CUDA(self):
        with patch('builtins.__import__', self.no_torch), patch('builtins.print'):
            result = bench.main([])
        self.assertFalse(result['execute'])
        self.assertIn('all-six link contention', result['not_measured'])

    def test_invalid_GPU_or_missing_COMMON_refused_before_import(self):
        with patch('builtins.__import__', self.no_torch):
            with self.assertRaises(ValueError):
                bench.measure(6)
            with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '5'}, clear=True):
                with self.assertRaises(ValueError):
                    bench.measure(5)

    def test_buffers_are_bounded_and_larger_than_L2(self):
        self.assertGreater(bench.COPY_BYTES, 96 * 1024 ** 2)
        for m, k, n in bench.GEMM_SHAPES:
            self.assertLess(2 * (m * k + n * k + m * n), bench.DEVICE_CAP_BYTES)
        self.assertLess(2 * bench.COPY_BYTES, bench.DEVICE_CAP_BYTES)


if __name__ == '__main__':
    unittest.main()
