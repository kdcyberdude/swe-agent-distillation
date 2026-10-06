"""CPU terminal-refusal fixtures; no valid capacity receipt is constructed."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import launch_V6_nonzero_short_combined_capacity_parent_v1 as parent


class IndependentTerminalRefusal(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.tmp = tempfile.TemporaryDirectory(prefix='CPU_peer_terminal_refusal_', dir=LAB / 'reports')
        self.directory = Path(self.tmp.name)
        self.manifest = self.directory / 'CPU_fixture_manifest.json'
        self.manifest.write_text(json.dumps({'kind': parent.worker.KIND, 'unit': 'CPU_fixture.service'}))
        self.owner = {'unit': 'CPU_fixture.service', 'invocation_id': 'CPU_fixture_only',
            'main_pid': 123456789, 'main_start_ticks': 123456789}
        (self.directory / 'parent_owned_v1.json').write_text(json.dumps(self.owner))
        self.row = {'kind': 'ROOT_V6_nonzero_short_combined_capacity_terminal_v1',
            'status': 'pass', 'current_boot_id': parent.profile.current_boot(),
            'manifest_sha256': hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
            **self.owner, 'natural_terminal': True, 'all_child_return_codes_zero': True,
            'exact_original_lease_closed': True, 'actual_unit_memory_peak_bytes': 150 * 2**30,
            'actual_cgroup_memory_max_bytes': 192 * 2**30}
        self.path = self.directory / 'CPU_fixture_always_invalid_terminal.json'

    def tearDown(self):
        self.tmp.cleanup()
        self.assertFalse(torch.cuda.is_initialized())

    def test_wrong_owner_epoch_exit_lease_boot_or_final_memory_refuses_before_raw_rows(self):
        cases = [('natural_terminal', False), ('all_child_return_codes_zero', False),
            ('exact_original_lease_closed', False), ('current_boot_id', 'old_boot'),
            ('unit', 'other.service'), ('invocation_id', 'other_epoch'),
            ('main_pid', 1), ('main_start_ticks', 1), ('manifest_sha256', '0' * 64),
            ('actual_unit_memory_peak_bytes', 160 * 2**30 + 1),
            ('actual_cgroup_memory_max_bytes', 192 * 2**30 + 1)]
        for key, wrong in cases:
            self.path.write_text(json.dumps({**self.row, key: wrong}))
            link = {'path': str(self.path), 'sha256': hashlib.sha256(self.path.read_bytes()).hexdigest()}
            with self.subTest(key=key), patch.object(parent.worker, 'source_gate'), \
                patch.object(parent.c, 'verify_pins', side_effect=AssertionError('Invalid terminal must fail before raw closure')):
                with self.assertRaises(RuntimeError): parent.verify_actual_capacity(self.manifest, link)

    def test_missing_terminal_or_wrong_actual_file_hash_cannot_reach_raw_rows(self):
        self.path.write_text(json.dumps({**self.row, 'natural_terminal': False}))
        for path in (self.path, self.directory / 'CPU_fixture_absent_terminal.json'):
            with self.subTest(path=path.name), patch.object(parent.worker, 'source_gate'), \
                patch.object(parent.c, 'verify_pins', side_effect=AssertionError('Missing terminal must fail before raw closure')):
                with self.assertRaises((FileNotFoundError, ValueError)):
                    parent.verify_actual_capacity(self.manifest, {'path': str(path), 'sha256': '0' * 64})


if __name__ == '__main__':
    unittest.main()
