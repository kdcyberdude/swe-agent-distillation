"""Independent CPU storage/lifecycle checks; fixtures confer no runtime qualification."""
import copy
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
import resum_grpo_training_native_value_v6 as original
import resum_grpo_training_native_value_v6_short_CPU_cache_v1 as candidate


class IndependentLifecycle(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.old_flags = (torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled())
        self.old_workspace = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
        self.layer = candidate.packed._current_layer
        self.readout = candidate.packed.cache_readout
        self.limit = candidate.packed.CPU_LIMIT_BYTES
        self.assertIsNone(candidate._PROFILE_SCOPE)
        candidate.packed.clear_native_marlin_caches()
        torch.use_deterministic_algorithms(True, warn_only=False)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        self.args = SimpleNamespace(CPU_fixture_only=True)
        self.selected = {'whole_CPU_cache_enabled': True, 'CPU_fixture_only': True}

    def tearDown(self):
        self.assertIsNone(candidate._PROFILE_SCOPE)
        self.assertIs(candidate.packed._current_layer, self.layer)
        self.assertIs(candidate.packed.cache_readout, self.readout)
        self.assertEqual(candidate.packed.CPU_LIMIT_BYTES, self.limit)
        candidate.packed.clear_native_marlin_caches()
        torch.use_deterministic_algorithms(self.old_flags[0], warn_only=self.old_flags[1])
        if self.old_workspace is None: os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
        else: os.environ['CUBLAS_WORKSPACE_CONFIG'] = self.old_workspace
        self.assertFalse(torch.cuda.is_initialized())

    def test_original_math_code_and_only_declared_storage_contract_delta(self):
        for name in ('paper_segment_loss', 'native_surrogate_value', 'backward_segment', '_update',
            'audit_rollout_parity', 'serialized_segment_schedule', 'save_adapter', 'save_rank_state',
            'restore_resume', 'native_score_tensor', 'independent_head_values'):
            self.assertIs(getattr(candidate, name).__code__, getattr(original, name).__code__, name)
        self.assertIs(candidate._legacy_guarded_step_core.__code__, original.guarded_optimizer_step.__code__)
        self.assertIs(candidate._legacy_update_core.__code__, original.update.__code__)
        original.configure_policy_factory('qat_bf16_recomputed_policy_v25')
        candidate.configure_policy_factory('qat_bf16_recomputed_policy_v25')
        self.assertEqual(candidate.CONTRACT, {**original.CONTRACT, **candidate.profile.CONTRACT_DELTA})
        self.assertEqual(candidate.CONTRACT['kind'], 'resum_grpo_training_native_value_v6')

    def test_original_fallback_never_changes_storage_objects_metrics_or_flags(self):
        selected = {'whole_CPU_cache_enabled': False, 'maximum_combined_tokens': 32768}
        candidate.packed._CPU_CACHE['existing'] = 'CPU_fixture_only'
        caches = (id(candidate.packed._CPU_CACHE), id(candidate.packed._GPU_CACHE), copy.deepcopy(candidate.packed._METRICS))
        flags = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
        with patch.object(candidate.profile, 'actual_memory_gate') as memory:
            with candidate.storage_scope(self.args, selected) as state:
                self.assertIsNone(state)
                self.assertIs(candidate.packed._current_layer, self.layer)
                self.assertIs(candidate.packed.cache_readout, self.readout)
                self.assertEqual(candidate.packed.CPU_LIMIT_BYTES, self.limit)
            memory.assert_not_called()
        self.assertEqual(caches, (id(candidate.packed._CPU_CACHE), id(candidate.packed._GPU_CACHE), candidate.packed._METRICS))
        self.assertEqual(candidate.packed._CPU_CACHE, {'existing': 'CPU_fixture_only'})
        self.assertEqual(flags, (torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(), os.environ.get('CUBLAS_WORKSPACE_CONFIG')))

    def test_lazy_retention_preserves_selector_limit_then_closes_before_step(self):
        order = []
        def memory(args, selection, before_cache):
            order.append('memory_before_cache' if before_cache else 'memory_before_step')
            if before_cache: self.assertEqual(candidate.packed.CPU_LIMIT_BYTES, self.limit)
            else: self.assertIs(candidate.packed._current_layer, self.layer)
            return {'CPU_fixture_only': True}
        def original_step(policy, optimizer):
            order.append('original_guarded_step')
            self.assertEqual(candidate.packed.CPU_LIMIT_BYTES, self.limit)
            self.assertEqual(candidate.packed._CPU_CACHE, {})
            self.assertEqual(candidate.packed._GPU_CACHE, {})
            self.assertTrue(candidate._PROFILE_SCOPE['released'])
        candidate._PROFILE_ARGS = self.args
        with patch.object(candidate.profile, 'actual_memory_gate', side_effect=memory), \
            patch.object(candidate, '_legacy_guarded_step_core', side_effect=original_step) as step:
            with candidate.storage_scope(self.args, self.selected) as state:
                self.assertFalse(state['activated'])
                self.assertEqual(candidate.packed.CPU_LIMIT_BYTES, self.limit)
                self.assertEqual(order, [])
                candidate.packed._current_layer(0, 0)
                candidate.packed._CPU_CACHE['layer0'] = 'CPU_fixture_only'
                candidate.packed._current_layer(0, 1)
                self.assertEqual(candidate.packed._CPU_CACHE, {'layer0': 'CPU_fixture_only'})
                self.assertEqual(candidate.packed._GPU_CACHE[0]['layer'], 1)
                self.assertEqual(candidate.packed.CPU_LIMIT_BYTES, candidate.profile.FULL_CPU_BYTES)
                candidate.guarded_optimizer_step(None, None)
                self.assertEqual(state['final_readout']['CPU_cache_scope'], 'whole_checkpoint_until_before_sole_step')
            step.assert_called_once_with(None, None)
        self.assertEqual(order, ['memory_before_cache', 'memory_before_step', 'original_guarded_step'])

    def test_first_projection_memory_failure_never_activates_and_restores(self):
        with patch.object(candidate.profile, 'actual_memory_gate', side_effect=RuntimeError('injected memory refusal')):
            with self.assertRaisesRegex(RuntimeError, 'injected memory refusal'):
                with candidate.storage_scope(self.args, self.selected) as state:
                    candidate.packed._current_layer(0, 0)
        self.assertFalse(state['activated'])
        self.assertTrue(state['released'])

    def test_failure_after_activation_restores_and_clears_all_retained_bytes(self):
        with patch.object(candidate.profile, 'actual_memory_gate', return_value={'CPU_fixture_only': True}):
            with self.assertRaisesRegex(RuntimeError, 'injected backward failure'):
                with candidate.storage_scope(self.args, self.selected) as state:
                    candidate.packed._current_layer(0, 0)
                    candidate.packed._CPU_CACHE['retained'] = 'CPU_fixture_only'
                    raise RuntimeError('injected backward failure')
        self.assertTrue(state['released'])
        self.assertEqual(candidate.packed._CPU_CACHE, {})
        self.assertEqual(candidate.packed._GPU_CACHE, {})

    def test_unmatched_common_controls_refuse_before_storage_mutation(self):
        for deterministic, warn_only, workspace in ((False, False, ':4096:8'),
            (True, True, ':4096:8'), (True, False, ':16:8')):
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = workspace
            with self.assertRaises((AssertionError, RuntimeError, ValueError)):
                with candidate.storage_scope(self.args, self.selected): self.fail('Invalid COMMON mode admitted')
            self.assertIsNone(candidate._PROFILE_SCOPE)
            self.assertIs(candidate.packed._current_layer, self.layer)
            self.assertEqual(candidate.packed.CPU_LIMIT_BYTES, self.limit)

    def test_effective_inherited_update_installs_and_closes_all60_before_step(self):
        self.effective_attention_update(False)

    def test_effective_inherited_update_failure_closes_all60_and_factory(self):
        self.effective_attention_update(True)

    def effective_attention_update(self, fail):
        configs = [SimpleNamespace(_attn_implementation='gemma_tiled_efficient_training_v8') for _ in range(61)]
        policy = SimpleNamespace(config=configs[0], text_model=SimpleNamespace(layers=[
            SimpleNamespace(self_attn=SimpleNamespace(config=config)) for config in configs[1:]]))
        factory = SimpleNamespace(init_policy=lambda *args, **kwargs: (policy, None))
        events = []
        def inherited_core(args):
            events.append('inherited_core')
            self.assertIsNot(candidate.factory, factory)
            self.assertEqual(candidate.packed.CPU_LIMIT_BYTES, self.limit)
            observed, unused = candidate.factory.init_policy(None, None)
            self.assertIs(observed, policy)
            self.assertTrue(all(config._attn_implementation == 'gemma_short_local_head8_attention_v1' for config in configs))
            candidate.packed._current_layer(0, 0)
            candidate.packed._CPU_CACHE['retained'] = 'CPU_fixture_only'
            if fail: raise RuntimeError('injected inherited core failure')
            candidate.guarded_optimizer_step(policy, None)
            return 'CPU_fixture_only'
        def original_step(policy, optimizer):
            events.append('original_guarded_step')
            self.assertTrue(all(config._attn_implementation == 'gemma_tiled_efficient_training_v8' for config in configs))
            self.assertIs(candidate.factory, factory)
            self.assertIs(candidate.packed._current_layer, self.layer)
            self.assertEqual(candidate.packed.CPU_LIMIT_BYTES, self.limit)
            self.assertEqual(candidate.packed._CPU_CACHE, {})
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(policy_factory='qat_bf16_recomputed_policy_v25', resume=None,
                resume_compatibility=None, output=Path(directory) / 'updated', preflight=True, backward_only=False)
            with patch.object(candidate, 'factory', factory), \
                patch.object(candidate, '_legacy_configure_core', side_effect=lambda name: setattr(candidate, 'factory', factory)), \
                patch.object(candidate, 'selection', return_value=self.selected), \
                patch.object(candidate, '_inherited_update', side_effect=inherited_core), \
                patch.object(candidate, '_legacy_guarded_step_core', side_effect=original_step) as step, \
                patch.object(candidate.profile, 'actual_memory_gate', return_value={'CPU_fixture_only': True}):
                # Run the actual inherited V5/V6 update wrappers, including their
                # configure_policy_factory call; stop only at the GPU-heavy core.
                if fail:
                    with self.assertRaisesRegex(RuntimeError, 'injected inherited core failure'): candidate.update(args)
                    step.assert_not_called()
                else:
                    self.assertEqual(candidate.update(args), 'CPU_fixture_only')
                    step.assert_called_once_with(policy, None)
                self.assertIs(candidate.factory, factory)
                self.assertTrue(all(config._attn_implementation == 'gemma_tiled_efficient_training_v8' for config in configs))
                self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertEqual(events, ['inherited_core'] if fail else ['inherited_core', 'original_guarded_step'])


if __name__ == '__main__':
    unittest.main()
