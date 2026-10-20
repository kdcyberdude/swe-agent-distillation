"""Reject incomplete or misleading component speed evidence."""
import copy
from pathlib import Path
import tempfile
import unittest

import inference_adk_qat_global_small_closure as audit
from inference_adk_qat_global_small_closure import timing_ratios


def fixture():
    times = {'native': 100.0, 'tile32_w4_s3': 10.0, 'SMALL16': 9.5}
    return dict(timings={mode: {backend: {state: [dict(GPU_ms=value, wall_ms=value) for _ in range(10)]
                for state in ('warm', 'evicted_256MiB')} for backend, value in times.items()}
                for mode in ('eager', 'cuda_graph')},
        medians={mode: {backend: {state: value for state in ('warm', 'evicted_256MiB')}
                 for backend, value in times.items()} for mode in ('eager', 'cuda_graph')})


class Evidence(unittest.TestCase):
    def test_changed_runtime_input_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'input.json'
            path.write_text('original')
            expected = {str(path): audit.sha(path)}
            audit.verify_inputs(expected)
            path.write_text('changed')
            with self.assertRaises(AssertionError):
                audit.verify_inputs(expected)

    def test_worker_imports_from_actual_shallow_container_path(self):
        namespace = dict(__file__='/code/inference_adk_qat_global_small_closure.py', __name__='audit_import_test')
        exec(compile(Path(audit.__file__).read_text(), namespace['__file__'], 'exec'), namespace)
        self.assertTrue(callable(namespace['numeric_worker']))

    def test_compares_with_qualified_M32_instead_of_slow_native(self):
        ratios = timing_ratios(fixture())
        self.assertAlmostEqual(ratios['cuda_graph']['warm'], 10.0 / 9.5)
        self.assertLess(ratios['cuda_graph']['warm'], 1.10)

    def test_missing_cache_state_rejected(self):
        row = fixture()
        del row['timings']['cuda_graph']['SMALL16']['evicted_256MiB']
        with self.assertRaises(AssertionError):
            timing_ratios(row)

    def test_insufficient_samples_rejected(self):
        row = fixture()
        row['timings']['cuda_graph']['SMALL16']['warm'].pop()
        with self.assertRaises(AssertionError):
            timing_ratios(row)

    def test_nonpositive_or_nonfinite_samples_rejected(self):
        for value in (0.0, -1.0, float('nan'), float('inf')):
            with self.subTest(value=value):
                row = fixture()
                row['timings']['eager']['SMALL16']['warm'][0]['GPU_ms'] = value
                with self.assertRaises(AssertionError):
                    timing_ratios(row)

    def test_claimed_median_cannot_replace_observed_samples(self):
        row = copy.deepcopy(fixture())
        row['medians']['cuda_graph']['SMALL16']['warm'] = .01
        with self.assertRaises(AssertionError):
            timing_ratios(row)


if __name__ == '__main__':
    unittest.main()
