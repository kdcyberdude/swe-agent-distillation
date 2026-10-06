"""Reuse precise CPU lifecycle fixtures against the new effective generator."""
import os
from pathlib import Path
import sys
import unittest

assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import torch
import test_resum_V6_short_CPU_cache_profile_v1_peer_lifecycle as previous_fixtures
import resum_grpo_training_native_value_v6_short_CPU_cache_v1 as previous
import resum_grpo_training_native_value_v6_short_CPU_cache_v2 as candidate
import native_V6_short_CPU_cache_source_compatibility_v2 as profile


class EffectiveCurrentLifecycle(unittest.TestCase):
    def exercise_existing_fixture(self, name):
        # Only the CPU fixture's module variable changes, never implementation.
        original = previous_fixtures.candidate
        previous_fixtures.candidate = candidate
        fixture = previous_fixtures.IndependentLifecycle(name)
        try:
            fixture.setUp()
            try: getattr(fixture, name)()
            finally: fixture.tearDown()
        finally:
            previous_fixtures.candidate = original
        self.assertIsNone(previous._PROFILE_SCOPE)
        self.assertFalse(torch.cuda.is_initialized())

    def test_identical_generator_code_is_bound_to_new_globals_and_reader(self):
        self.assertIs(candidate.storage_scope.__wrapped__.__code__, previous.storage_scope.__wrapped__.__code__)
        self.assertIs(candidate.storage_scope.__wrapped__.__globals__, candidate.__dict__)
        self.assertIs(candidate.storage_scope.__wrapped__.__globals__['profile'], profile)
        self.assertIs(candidate.update.__globals__, candidate.__dict__)
        self.assertIs(candidate.guarded_optimizer_step.__globals__, candidate.__dict__)
        self.assertFalse(torch.cuda.is_initialized())

    def test_lazy_projection_uses_new_memory_reader_and_releases_before_step(self):
        self.exercise_existing_fixture('test_lazy_retention_preserves_selector_limit_then_closes_before_step')

    def test_effective_inherited_update_restores_all61_configs_before_step(self):
        self.exercise_existing_fixture('test_effective_inherited_update_installs_and_closes_all60_before_step')

    def test_effective_inherited_update_failure_restores_all61_configs(self):
        self.exercise_existing_fixture('test_effective_inherited_update_failure_closes_all60_and_factory')

    def test_first_projection_refusal_cannot_leave_retained_bytes_or_scope(self):
        self.exercise_existing_fixture('test_first_projection_memory_failure_never_activates_and_restores')

    def test_original32768_fallback_preserves_cache_objects_and_flags(self):
        self.exercise_existing_fixture('test_original_fallback_never_changes_storage_objects_metrics_or_flags')


if __name__ == '__main__':
    unittest.main()
