"""CPU selection fixtures; no invented capacity or model proof is published."""
import copy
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
import native_V6_short_CPU_cache_source_compatibility_v2 as profile
import resum_grpo_training_native_value_v6_short_CPU_cache_v2 as learner


class ActualQualificationRequired(RuntimeError):
    pass


class EarnedCurrentSelection(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.tmp = tempfile.TemporaryDirectory(prefix='CPU_peer_geometry_', dir=LAB / 'reports')
        self.directory = Path(self.tmp.name)
        self.args = SimpleNamespace(policy_version='native-p2', rollouts=self.directory / 'rollouts.json',
            provenance=self.directory / 'provenance.json', native_current_values=self.directory / 'native.json',
            cache_qualification={'path': str(self.directory / 'proof_never_created.json'), 'sha256': '0' * 64})
        self.args.provenance.write_text('{}'); self.args.native_current_values.write_text('{}')
        self.write_calls(9896, 2048)
        self.policy = {'version': 'native-p2', 'checkpoint': 'CPU_fixture_checkpoint'}

    def tearDown(self):
        self.tmp.cleanup()
        self.assertFalse(torch.cuda.is_initialized())

    def write_calls(self, combined, actions):
        records = [{'policy_checkpoint': 'CPU_fixture_checkpoint', 'segments': [
            {'input_ids': [1] * combined, 'action_mask': [True] * actions + [False] * (combined - actions)},
            {'input_ids': [1] * 100, 'action_mask': [False] * 99 + [True]}]}]
        self.args.rollouts.write_text(json.dumps(records))

    def assert_original(self, selected):
        self.assertFalse(selected['whole_CPU_cache_enabled'])
        self.assertFalse(selected['short_local_head8_enabled'])
        self.assertFalse(selected['strict_COMMON_deterministic_algorithms'])
        self.assertIsNone(selected['actual_cache_qualification'])
        self.assertIsNone(selected['CUBLAS_WORKSPACE_CONFIG'])
        self.assertEqual(selected['effective_attention_backend'], 'gemma_tiled_efficient_training_v8')
        self.assertEqual(selected['effective_CPU_cache_limit_bytes'], profile.ORIGINAL_CPU_BYTES)

    def test_absent_or_global_overbound_never_requests_capacity(self):
        with patch.object(profile, 'qualified_state_available') as available, \
            patch.object(profile, 'qualification_gate') as qualify:
            self.args.cache_qualification = None
            self.assert_original(learner.selection(self.args))
            self.args.cache_qualification = {'path': 'CPU_fixture', 'sha256': '0' * 64}
            self.write_calls(16385, 2048); self.assert_original(learner.selection(self.args))
            self.write_calls(16384, 8193); self.assert_original(learner.selection(self.args))
            available.assert_not_called(); qualify.assert_not_called()

    def test_observed_bounds_enable_exact_group_and_one_token_overflow_falls_back(self):
        original_factory = learner.factory
        original_layer = learner.packed._current_layer
        original_limit = learner.packed.CPU_LIMIT_BYTES
        with patch.object(profile, 'qualified_state_available', return_value=True) as available, \
            patch.object(profile, 'qualification_gate', return_value={
                'maximum_combined_tokens': 9896, 'maximum_action_tokens': 2048}):
            selected = learner.selection(self.args)
            self.assertTrue(selected['whole_CPU_cache_enabled'])
            self.assertEqual(selected['effective_CPU_cache_limit_bytes'], profile.FULL_CPU_BYTES)
            available.assert_called_once_with(self.args.cache_qualification, self.policy, profile.group_links(self.args))
            self.write_calls(9897, 2048); self.assert_original(learner.selection(self.args))
            self.write_calls(9896, 2049); self.assert_original(learner.selection(self.args))
        self.assertIs(learner.factory, original_factory)
        self.assertIs(learner.packed._current_layer, original_layer)
        self.assertEqual(learner.packed.CPU_LIMIT_BYTES, original_limit)
        self.assertFalse(torch.are_deterministic_algorithms_enabled())

    def test_missing_stale_wrong_policy_or_group_cannot_reach_deep_qualification(self):
        group = profile.group_links(self.args)
        row = {'qualified_current_policy': self.policy, 'qualified_group': group,
            'current_boot_id': profile.current_boot(), 'status': 'pass', 'root_short_cache_execution_qualified': True}
        with patch.object(Path, 'is_file', return_value=False), patch.object(profile, 'checked') as checked:
            self.assertFalse(profile.qualified_state_available(self.args.cache_qualification, self.policy, group))
            checked.assert_not_called()
        variants = [('qualified_current_policy', {'version': 'native-p3', 'checkpoint': self.policy['checkpoint']}),
            ('qualified_current_policy', {'version': 'base', 'checkpoint': profile.BASE_POLICY_CHECKPOINT}),
            ('qualified_group', {**group, 'native_current_values': {'path': group['native_current_values']['path'], 'sha256': '0' * 64}}),
            ('current_boot_id', 'old-boot'), ('status', 'CPU_source_pass'),
            ('root_short_cache_execution_qualified', False)]
        for key, wrong in variants:
            with self.subTest(key=key):
                modified = copy.deepcopy(row); modified[key] = wrong
                with patch.object(Path, 'is_file', return_value=True), \
                    patch.object(profile, 'checked', return_value=modified), \
                    patch.object(profile, 'qualification_gate') as qualify:
                    self.assertFalse(profile.qualified_state_available(self.args.cache_qualification, self.policy, group))
                    qualify.assert_not_called()

    def test_matching_summary_still_requires_actual_deep_proof(self):
        group = profile.group_links(self.args)
        row = {'qualified_current_policy': self.policy, 'qualified_group': group,
            'current_boot_id': profile.current_boot(), 'status': 'pass', 'root_short_cache_execution_qualified': True}
        with patch.object(Path, 'is_file', return_value=True), patch.object(profile, 'checked', return_value=row), \
            patch.object(profile, 'qualification_gate', side_effect=ActualQualificationRequired('actual proof required')) as qualify:
            with self.assertRaises(ActualQualificationRequired):
                profile.qualified_state_available(self.args.cache_qualification, self.policy, group)
            qualify.assert_called_once_with(self.args.cache_qualification)


if __name__ == '__main__':
    unittest.main()
