"""Independent real-file CPU checks for the diagnostic Path-only correction."""
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import launch_BASE_cache_matched_cycle_parent_v2 as corrected


class RealPathBoundary(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.path = LAB / 'reports/BASE_cache_matched_cycle_v1_independent_source_review.json'
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.spec = {'path': str(self.path), 'sha256': self.digest}

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_real_string_failure_isolated_and_real_corrected_links_identical(self):
        expected = corrected._original_controls.checked(self.path, self.digest)
        with self.assertRaisesRegex(AttributeError, 'read_bytes'):
            corrected._original_controls.checked(str(self.path), self.digest)
        self.assertEqual(corrected.c.checked(str(self.path), self.digest), expected)
        self.assertEqual(corrected.c.checked(self.path, self.digest), expected)
        self.assertIs(corrected.frozen.c, corrected._original_controls)

    def test_real_review_gate_and_wrong_digest_preserve_original_checks(self):
        packet_digest = hashlib.sha256(corrected.PACKET.read_bytes()).hexdigest()
        self.assertEqual(corrected.review_gate(self.spec, packet_digest), json.loads(self.path.read_text()))
        with self.assertRaises(RuntimeError):
            corrected.review_gate({**self.spec, 'sha256': '0' * 64}, packet_digest)
        with self.assertRaises(RuntimeError):
            corrected.review_gate(self.spec, '0' * 64)

    def test_original_function_globals_and300_sources_and_coordinator_entry(self):
        for name in ('build', 'coordinator', 'verify_complete_cycle', 'compare_completed', 'review_gate'):
            function = getattr(corrected, name)
            self.assertIs(function, getattr(corrected.original, name))
            self.assertIs(function.__globals__, corrected.original.__dict__)
        self.assertEqual(Path(corrected.original.__file__).resolve(), Path(corrected.__file__).resolve())
        old = json.loads(corrected.PACKET.read_text())['source_sha256']
        current = corrected.source_pins()
        self.assertEqual(len(old), 300)
        self.assertTrue(all(current.get(key) == value for key, value in old.items()))
        wrapper = Path(corrected.__file__).resolve()
        self.assertEqual(current[str(wrapper.relative_to(ROOT))], hashlib.sha256(wrapper.read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()
