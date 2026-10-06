"""Focused provider lifetime and old physical-layout comparisons; CPU only."""
import hashlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import BASE_shared_host_backward_comparison_v1 as candidate
import torch


class SharedPreparedObserverTests(unittest.TestCase):
    def setUp(self):
        self.q = torch.arange(8, dtype=torch.int32).reshape(2, 4)
        self.scales = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)
        self.spec = {'group_stems': ('q', 'k', 'k'), 'group_shape': (2, 32)}
        self.inputs = {'rollouts': [], 'cache_active_segments': [
            type('Segment', (), {'input_ids': list(range(64)), 'action_mask': [True] * 64})()]}
        candidate.native.clear_native_marlin_caches()

    def tearDown(self):
        candidate.native.clear_native_marlin_caches()

    def test_original_physical_hash_layout_and_repeated_lookup(self):
        observer = candidate.PreparedObserver(lambda spec: (self.q, self.scales))
        with observer.scope(self.inputs, True) as profile:
            for _ in range(3):
                self.assertIs(observer(self.spec)[0], self.q)
            row = profile['prepared_buffers']['q|k|k']
            self.assertEqual(row['q_sha256'], hashlib.sha256(self.q.numpy().tobytes()).hexdigest())
            self.assertEqual(row['scale_sha256'], hashlib.sha256(self.scales.view(torch.uint16).numpy().tobytes()).hexdigest())
            self.assertEqual((row['q_shape'], row['scale_shape'], row['bytes']), ([2, 4], [2, 2], 40))
            self.assertEqual((profile['shared_provider_calls'], profile['prepared_unique_bytes']), (3, 40))
            with self.assertRaisesRegex(ValueError, 'One explicit'):
                with observer.scope(self.inputs, True):
                    pass
        self.assertIsNone(observer.profile)

    def test_exception_restores_observer_and_original_cache_functions(self):
        before = (candidate.native._native_prepared, candidate.native._current_layer)
        observer = candidate.PreparedObserver(lambda spec: (_ for _ in ()).throw(RuntimeError('fixture-provider-error')))
        with self.assertRaisesRegex(RuntimeError, 'fixture-provider-error'):
            with observer.scope(self.inputs, True):
                observer(self.spec)
        self.assertIsNone(observer.profile)
        self.assertEqual(before, (candidate.native._native_prepared, candidate.native._current_layer))
        self.assertFalse(candidate.native._CPU_CACHE or candidate.native._GPU_CACHE)

    def test_refuse_a_private_cpu_cache_before_clearing_it(self):
        observer = candidate.PreparedObserver(lambda spec: (self.q, self.scales))
        candidate.native._CPU_CACHE['fixture-private'] = (self.q, self.scales)
        with self.assertRaisesRegex(RuntimeError, 'private prepared CPU cache'):
            with observer.scope(self.inputs, True):
                pass
        self.assertIn('fixture-private', candidate.native._CPU_CACHE)


if __name__ == '__main__':
    unittest.main()
