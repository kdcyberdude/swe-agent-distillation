"""Focused caller-boundary regressions; all operands are tiny CPU fixtures."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'adapters')]
import torch
import qat_bf16_recomputed_policy_v25_shared_host_mlp_cache_v1 as caller
from test_qat_bf16_recomputed_policy_v25_shared_host_mlp_cache_v1 import CallerChecks, spec


class PeerCaller(unittest.TestCase):
    def setUp(self):
        self.fixture = CallerChecks()
        self.fixture.setUp()

    def tearDown(self):
        self.fixture.tearDown()

    def test_effective_rebound_MLP_forward_and_backward_use_original_CPU_weight(self):
        f = self.fixture
        f.test_only180_MLP_callbacks_change_original_factory_unchanged()
        module = f.policy.text_model.layers[5].mlp.gate_proj
        module.weight = torch.nn.Parameter(torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16), requires_grad=False)
        inputs = torch.tensor([[2, 1]], dtype=torch.bfloat16, requires_grad=True)
        cotangent = torch.tensor([[1, 2]], dtype=torch.bfloat16)
        actual = []

        def CPU_numeric_forward(x, selected, provider):
            actual.append((selected, provider))
            return torch.nn.functional.linear(x, module.weight)

        previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        try:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            with patch.dict(caller.leaf.shared._scope, {'shared_native_forward': CPU_numeric_forward}), \
                    patch.object(caller.comparison.original.storage, 'workload_bounds', return_value={}):
                with caller.factory_scope(f.storage):
                    with caller.backward_scope(f.storage, f.observer):
                        with f.observer.scope({}, True):
                            output = module(inputs)
                            output.backward(cotangent)
                            self.assertFalse(f.storage.cache.empty())
                            self.assertEqual(f.storage.cache.readout()['copy_calls'], 1)
                            self.assertEqual(f.storage.cache.readout()['active_layer'], 5)
                        self.assertTrue(f.storage.cache.empty())
                    caller.clear_before_step(f.storage)
            self.assertTrue(torch.equal(output.detach(), torch.tensor([[4, 10]], dtype=torch.bfloat16)))
            self.assertTrue(torch.equal(inputs.grad, cotangent.matmul(module.weight)))
            self.assertIs(actual[0][0], module._actor_native_marlin_spec)
            self.assertTrue(callable(actual[0][1]))
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous

    def test_failed_original_profiler_entry_clears_and_restores_owned_aliases(self):
        f = self.fixture
        with patch.dict(caller.native._CPU_CACHE, {'invalid_private_fixture': object()}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'private prepared CPU cache'):
                with caller.backward_scope(f.storage, f.observer):
                    f.stage()
                    with f.observer.scope({}, True):
                        self.fail('Original profiler entry must refuse')
            self.assertTrue(f.storage.cache.empty())
            self.assertIsNone(f.observer.profile)
            self.assertNotIn('scope', vars(f.observer))
            self.assertIs(caller.norm.clear_native_marlin_gpu_cache, caller._NORM_CLEAR)

    def test_foreign_observer_scope_override_refuses_after_cleanup(self):
        f = self.fixture
        with self.assertRaisesRegex(ValueError, 'Original profiler must close'):
            with caller.backward_scope(f.storage, f.observer):
                f.stage()
                f.observer.scope = lambda *args: None
        self.assertTrue(f.storage.cache.empty())
        self.assertNotIn('scope', vars(f.observer))
        self.assertIsNone(caller._ACTIVE)
        caller.clear_before_step(f.storage)


if __name__ == '__main__':
    unittest.main()
