"""Reviewed proof pins must be carried without replacing existing admission."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'orchestration'))
import launch_BASE_shared_host_cycle_ROOT_v1 as root


class ReviewedSourcesTests(unittest.TestCase):
    def test_reviewed_additions_and_same_existing_pin_are_preserved(self):
        manifest = {'source_sha256': {'runtime.py': 'unchanged'}}
        root.include_reviewed_sources(manifest, {'source_sha256': {
            'runtime.py': 'unchanged', 'reviewed_cpu_check.py': 'reviewed'}})
        self.assertEqual(manifest['source_sha256'], {
            'runtime.py': 'unchanged', 'reviewed_cpu_check.py': 'reviewed'})

    def test_reviewed_conflict_cannot_replace_existing_source(self):
        manifest = {'source_sha256': {'runtime.py': 'unchanged'}}
        with self.assertRaisesRegex(RuntimeError, 'conflicts with existing admission'):
            root.include_reviewed_sources(manifest, {'source_sha256': {'runtime.py': 'different'}})
        self.assertEqual(manifest['source_sha256'], {'runtime.py': 'unchanged'})


if __name__ == '__main__':
    unittest.main()
