"""Two actual CPU entry-boundary checks; all source admission is real/dry."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import torch
import launch_actual_MLP_dense_cache_BCB_parent_v2 as old
import launch_actual_MLP_dense_cache_BCB_parent_v3 as c


class CPU(unittest.TestCase):
    def test_actual_default_main_build_with_real_pins_and_no_live_call(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        config = c.controls.load(c.CONFIG)
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            packet = Path(directory) / 'CPU_dry_fixture_packet.json'
            packet.write_text(json.dumps({'CPU_tests_passed': 12, 'CUDA_initialized': False,
                'kind': 'actual_MLP_dense_cache_BCB_v3_CPU_candidate', 'config_sha256': c.p.sha(c.CONFIG),
                'execution_source_sha256': config['source_sha256']}))
            output = io.StringIO()
            with patch.dict(c.main.__globals__, PACKET=packet,
                    live_preflight=lambda _: self.fail('No live resource calls in actual dry main')), \
                    patch.object(sys, 'argv', ['CPU_dry_fixture']), contextlib.redirect_stdout(output):
                c.main()
            row = json.loads(output.getvalue())
            self.assertTrue(row['CPU_dry_only']); self.assertEqual(row['resource_request']['physical_gpu_indices'], [5])
            self.assertEqual(row['optimizer_steps'], 0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_only_missing_standard_library_names_and_entry_bindings_changed(self):
        self.assertNotIn('argparse', old.main.__globals__)
        self.assertNotIn('json', old.main.__globals__)
        self.assertIs(c.main.__globals__['argparse'], c.argparse)
        self.assertIs(c.main.__globals__['json'], json)
        self.assertIs(c.main.__globals__['build'], c.build)
        self.assertIs(c.main.__globals__['review_gate'], c.review_gate)
        self.assertEqual(c.main.__code__.co_code, old.main.__code__.co_code)
        self.assertIn('actual_MLP_dense_cache_BCB_v3_independent_source_review', c.review_gate.__code__.co_consts)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
