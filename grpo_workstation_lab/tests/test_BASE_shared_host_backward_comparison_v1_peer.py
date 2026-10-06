"""Two CPU refusal paths through the actual reused profiler/core bindings."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import BASE_shared_host_backward_comparison_v1 as candidate
import resum_grpo_training_native_value_v4 as learner


class ActualGuardedProfilerPeer(unittest.TestCase):
    def setUp(self):
        self.flags = (torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled())
        torch.use_deterministic_algorithms(True, warn_only=False)
        self.addCleanup(lambda: torch.use_deterministic_algorithms(self.flags[0], warn_only=self.flags[1]))
        segment = SimpleNamespace(input_ids=(1, 2), action_mask=(False, True))
        self.inputs = {'rollouts': [SimpleNamespace(segments=[segment])],
            'control_deterministic_algorithms': True, 'zero_variance': False,
            'initial_BASE_diagnostic': True, 'group_iteration': 1,
            '_baseline_prepared_buffers': {str(index): {'CPU_refusal_fixture_only': index} for index in range(240)},
            '_baseline_selected_outputs': [{'CPU_refusal_fixture_only': True}]}
        self.before = copy.deepcopy(self.inputs)
        self.selected = learner.old.resum.selected_logprobs
        self.observer = candidate.PreparedObserver(lambda spec: (_ for _ in ()).throw(
            AssertionError('Provider must not be reached by refusal fixture')))

    def call(self, memory_gate):
        return candidate.run_branch(None, None, self.inputs, 'cpu', Path('/tmp'), {},
            self.observer, memory_gate)

    def check_restored(self):
        self.assertEqual(self.inputs, self.before)
        self.assertIs(learner.old.resum.selected_logprobs, self.selected)
        self.assertIsNone(self.observer.profile)
        self.assertFalse(candidate.native._CPU_CACHE or candidate.native._GPU_CACHE)
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(dist.is_initialized())

    def test_actual_memory_refusal_precedes_scope_and_core(self):
        called = []
        def refused(inputs):
            called.append(inputs)
            return {'whole_CPU_cache_memory_eligible': False, 'CPU_fixture_only': True}
        with patch.object(dist, 'all_reduce', lambda *args, **kwargs: None):
            with self.assertRaisesRegex(RuntimeError, 'refused before allocation'):
                self.call(refused)
        self.assertEqual(len(called), 1)
        self.assertIs(called[0], self.inputs)
        self.check_restored()

    def test_effective_full144_guard_refuses_wrong_world_and_restores(self):
        profiled = candidate.original._profiled
        full = profiled.__globals__['original'].run_branch
        self.assertIs(full, candidate.original._full_baseline)
        self.assertIs(full.__globals__['_full_backward'], candidate.original._guarded_full_backward)
        with patch.object(dist, 'all_reduce', lambda *args, **kwargs: None), \
                patch.object(dist, 'get_world_size', lambda: 5):
            with self.assertRaisesRegex(ValueError, 'Exactly six ranks and unchanged factory25 required'):
                self.call(lambda inputs: {'whole_CPU_cache_memory_eligible': True, 'CPU_fixture_only': True})
        self.check_restored()


if __name__ == '__main__':
    unittest.main()
