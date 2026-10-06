"""Independent CPU predicate fixtures; these never qualify an actual GPU run."""
import copy
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import native_V6_short_CPU_cache_source_compatibility_v1 as profile
import launch_BASE_cache_matched_cycle_parent_v1 as diagnostic


class IndependentQualification(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.spec = {'path': str(LAB / 'reports/CPU_fixture_never_created.json'), 'sha256': '0' * 64}
        memory = {'peak_bytes': 35 * 2**30, 'max_bytes': 192 * 2**30}
        candidate_memory = {'peak_bytes': 150 * 2**30, 'max_bytes': 192 * 2**30}
        self.envelope = {'maximum_combined_tokens': 8767, 'maximum_action_tokens': 2032,
            'actual_baseline_unit_memory_peak_bytes': memory['peak_bytes'],
            'actual_candidate_unit_memory_peak_bytes': candidate_memory['peak_bytes'],
            'actual_cgroup_memory_max_bytes': candidate_memory['max_bytes']}
        inventory = profile.load(LAB / 'inventory/hardware.json')['gpus']
        self.actual = {'report': {'arms': {diagnostic.ARMS[0]: {'actual_memory': memory},
            diagnostic.ARMS[1]: {'actual_memory': candidate_memory}}}, 'manifest': {}, 'owner': {},
            'qualified_model_state': 'initial_BASE_seed7_reconstruction_only',
            'qualified_max_combined_tokens': 8767, 'qualified_max_action_tokens': 2032,
            'arms': {arm: {'rows': {phase: {str(rank): {'physical_index': rank,
                'gpu_uuid': inventory[rank]['uuid'], 'status': 'diagnostic_update_export_reload_complete'
                if phase == 'update' else 'diagnostic_fresh_restore_complete'}
                for rank in range(6)} for phase in ('update', 'restore')}} for arm in diagnostic.ARMS}}
        self.row = {'kind': profile.QUALIFICATION_KIND, 'status': 'pass',
            'current_boot_id': profile.current_boot(), 'profile': profile.PROFILE,
            'comparison_tolerance': None, 'root_short_cache_execution_qualified': True,
            'production_source_packet': {'path': str(profile.PACKET), 'sha256': '1' * 64},
            'independent_profile_source_review': self.spec, 'actual_control_resolution': self.spec,
            'actual_matched_complete_cycle': self.spec, 'qualified_envelope': self.envelope,
            'qualified_current_policy': {'version': 'base', 'checkpoint': profile.BASE_POLICY_CHECKPOINT},
            'base_checkpoint_sha256': profile.adapter.BASE_SHA}

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def run_gate(self):
        with patch.object(profile, 'checked', return_value=self.row), \
            patch.object(profile, 'sha', return_value='1' * 64), \
            patch.object(profile, 'profile_review'), \
            patch.object(profile.control, 'verify', return_value={'branch_backend': {'control_deterministic_algorithms': True}}), \
            patch.object(diagnostic, 'verify_complete_cycle', return_value=self.actual) as complete:
            result = profile.qualification_gate(self.spec)
            complete.assert_called_once_with(self.spec)
            return result

    def test_each_of_all24_UUID_physical_rank_and_phase_status_is_required(self):
        result = self.run_gate()
        self.assertEqual(result['admitted_fresh_load_highwater_bytes'], 35 * 2**30)
        for arm in diagnostic.ARMS:
            for phase in ('update', 'restore'):
                for rank, row in self.actual['arms'][arm]['rows'][phase].items():
                    for key, wrong in (('gpu_uuid', 'CPU_fixture_wrong_UUID'),
                        ('physical_index', (int(rank) + 1) % 6), ('status', 'failed')):
                        original = row[key]
                        row[key] = wrong
                        with self.subTest(arm=arm, phase=phase, rank=rank, key=key):
                            with self.assertRaises(ValueError): self.run_gate()
                        row[key] = original

    def test_envelope_and_BASE_identity_cannot_be_widened_or_substituted(self):
        for key, wrong in (('maximum_combined_tokens', 16384), ('maximum_action_tokens', 8192),
            ('actual_candidate_unit_memory_peak_bytes', 161 * 2**30),
            ('actual_cgroup_memory_max_bytes', 224 * 2**30)):
            before = self.row['qualified_envelope']
            self.row['qualified_envelope'] = {**before, key: wrong}
            with self.subTest(key=key):
                with self.assertRaises(ValueError): self.run_gate()
            self.row['qualified_envelope'] = before
        original = copy.deepcopy(self.row['qualified_current_policy'])
        self.row['qualified_current_policy']['checkpoint'] = profile.adapter.BASE_SHA
        with self.assertRaises(ValueError): self.run_gate()
        self.row['qualified_current_policy'] = original
        self.row['base_checkpoint_sha256'] = '0' * 64
        with self.assertRaises(ValueError): self.run_gate()

    def test_no_tolerance_or_ROOT_CPU_shortcut_before_actual_complete_cycle(self):
        for key, wrong in (('comparison_tolerance', 0.01),
            ('root_short_cache_execution_qualified', False), ('current_boot_id', 'old-boot')):
            original = self.row[key]
            self.row[key] = wrong
            with patch.object(profile, 'checked', return_value=self.row), \
                patch.object(profile, 'sha', return_value='1' * 64), \
                patch.object(diagnostic, 'verify_complete_cycle') as complete:
                with self.assertRaises(ValueError): profile.qualification_gate(self.spec)
                complete.assert_not_called()
            self.row[key] = original


if __name__ == '__main__':
    unittest.main()
