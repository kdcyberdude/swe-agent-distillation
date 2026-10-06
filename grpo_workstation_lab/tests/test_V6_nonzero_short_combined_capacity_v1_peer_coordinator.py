"""CPU failure fixtures; no GPU child or successful closure is produced."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import launch_V6_nonzero_short_combined_capacity_parent_v1 as parent


class IndependentCoordinatorRefusal(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.tmp = tempfile.TemporaryDirectory(prefix='CPU_peer_coordinator_refusal_', dir=LAB / 'reports')
        self.directory = Path(self.tmp.name)
        self.path = self.directory / 'CPU_fixture_manifest.json'
        self.manifest = {'unit': 'CPU_fixture.service', 'coordinator_command': ['CPU_fixture'],
            'capacity_worker_command': ['CPU_FORBIDDEN_GPU_CHILD'], 'source_sha256': {},
            'resource_request': {'timeout_seconds': 1800}}
        self.path.write_text(json.dumps(self.manifest))
        self.owner = {'main_pid': os.getpid(), 'invocation_id': 'CPU_fixture_only',
            'control_group': Path('/proc/self/cgroup').read_text().strip().partition('0::')[2]}
        (self.directory / 'parent_owned_v1.json').write_text(json.dumps(self.owner))
        (self.directory / 'parent_admission_v1.json').write_text(json.dumps({
            'root_authorized_once': True, 'manifest_sha256': parent.p.sha(self.path)}))

    def tearDown(self):
        self.tmp.cleanup()
        self.assertFalse(torch.cuda.is_initialized())

    def write_row(self, rank, pid, ticks):
        path = self.directory / ('rank_%d_result.json' % rank)
        path.write_text(json.dumps({'rank': rank,
            'status': 'actual_nonzero_policy_combined_capacity_forward_backward_complete',
            'manifest_sha256': parent.p.sha(self.path), 'invocation_id': self.owner['invocation_id'],
            'source_sha256': {}, 'worker_pid': pid, 'worker_start_ticks': ticks}))

    def assert_no_success(self):
        self.assertFalse((self.directory / 'capacity_pre_retirement_closure_v1.json').exists())
        self.assertEqual(json.loads((self.directory / 'capacity_coordinator_failure_v1.json').read_text())['status'], 'failure')

    def test_child_exit0_cannot_close_a_still_live_actual_worker_epoch(self):
        ticks = int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19])
        self.write_row(0, os.getpid(), ticks)
        with patch.object(parent.worker, 'preflight'), patch.object(parent.c.p, 'identity'), \
            patch.dict(os.environ, {'INVOCATION_ID': self.owner['invocation_id']}), \
            patch.object(parent.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as child:
            with self.assertRaisesRegex(RuntimeError, 'worker epochs must close'): parent.coordinator(self.path)
            child.assert_called_once()
        self.assert_no_success()

    def test_missing_post_child_peak_never_uses_raw_peak_or_publishes_success(self):
        for rank in range(6): self.write_row(rank, 10**9 + rank, 100 + rank)
        original_read = Path.read_text
        def checked_read(path, *args, **kwargs):
            if path.name == 'memory.peak': raise FileNotFoundError('CPU fixture unavailable post-child memory.peak')
            return original_read(path, *args, **kwargs)
        with patch.object(parent.worker, 'preflight'), patch.object(parent.c.p, 'identity'), \
            patch.dict(os.environ, {'INVOCATION_ID': self.owner['invocation_id']}), \
            patch.object(parent.subprocess, 'run', return_value=SimpleNamespace(returncode=0)), \
            patch.object(Path, 'read_text', checked_read):
            with self.assertRaisesRegex(FileNotFoundError, 'unavailable post-child memory.peak'): parent.coordinator(self.path)
        self.assert_no_success()


if __name__ == '__main__':
    unittest.main()
