"""Conditional replay checks; synthetic fixtures never qualify real compaction."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'grpo_workstation_lab/adapters'), str(ROOT / 'grpo_workstation_lab/orchestration')]
import long32k_summary_attention_two_arm_world3_replay_v1 as entry
import long32k_summary_replay_binding_v1 as binding


class FocusedChecks(unittest.TestCase):
    def test_foreign_scope_rejected_before_any_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'manifest.json'
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Exact two-arm validation'):
                entry.preflight(path)
        self.assertFalse(torch.cuda.is_initialized())

    def test_synthetic_evidence_cannot_pass_validation(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'grpo_workstation_lab/reports') as directory:
            path = Path(directory) / 'evidence.json'
            path.write_text(json.dumps({'kind': 'long32k_summary_actual_postcompaction_replay_evidence_v1',
                'synthetic': True, 'validation_only': True, 'optimizer_admission': False}))
            digest = binding.sha(path)
            pins = {str(path.relative_to(ROOT)): digest}
            with self.assertRaisesRegex(RuntimeError, 'Standalone actual validation'):
                binding.validate({'path': str(path), 'sha256': digest}, pins)
        self.assertFalse(torch.cuda.is_initialized())

    def test_missing_genuine_episode_stops_freeze_without_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'evidence.json'
            with patch.object(binding, 'DIRECTORY', Path(directory) / 'absent'), \
                    patch.object(binding, 'ROOT', Path(directory)):
                with self.assertRaises(FileNotFoundError): binding.freeze(output)
            self.assertFalse(output.exists())
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
