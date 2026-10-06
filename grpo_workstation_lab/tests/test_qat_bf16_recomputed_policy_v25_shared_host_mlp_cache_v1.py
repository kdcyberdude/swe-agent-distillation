"""Tiny CPU-only caller/alias/lifetime fixtures; no original provider or model load."""
import sys
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))

import torch
from torch import nn

import qat_bf16_recomputed_policy_v25_shared_host_mlp_cache_v1 as caller


def spec(layer=5, projection='gate_proj'):
    stem = f'model.language_model.layers.{layer}.mlp.{projection}'
    return {'stem': stem, 'layer': layer, 'shape': (2, 2), 'path': 'tiny-fixture',
        'checkpoint_stat': (0, 0, 0, 0), 'group_stems': (stem,),
        'group_shape': (2, 2), 'output_slice': (0, 2)}


class CallerChecks(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.owner = SimpleNamespace(close=mock.Mock(side_effect=AssertionError('Never close borrowed backing')))
        self.base = SimpleNamespace(make_policy=lambda _: self.policy,
            init_policy=lambda *args: None, bf16_lora_forward=object(), profile='original',
            production_admission=False, actual_byte_gradient_capacity_or_speed_qualified=False)
        with mock.patch.object(caller.original, 'setup_shared_host_backing', return_value=self.base):
            self.storage = caller.setup_shared_host_mlp_cache(lambda *a: None, lambda *a: None,
                self.owner, 'a' * 64)
        self.observer = caller.comparison.PreparedObserver(lambda _: ())
        self.weight = torch.zeros((2, 2), dtype=torch.bfloat16)
        self.bindings = (caller.native._current_layer, caller.native._native_prepared,
            caller.native._CPU_CACHE, caller.native._GPU_CACHE, caller.native._METRICS)

    def tearDown(self):
        self.storage.cache.clear()
        self.assertIsNone(caller._ACTIVE)
        self.assertIs(caller.norm.clear_native_marlin_gpu_cache, caller._NORM_CLEAR)
        self.assertTrue(all(a is b for a, b in zip(self.bindings,
            (caller.native._current_layer, caller.native._native_prepared, caller.native._CPU_CACHE,
            caller.native._GPU_CACHE, caller.native._METRICS), strict=True)))
        self.owner.close.assert_not_called()
        self.assertFalse(torch.cuda.is_initialized())

    def stage(self):
        self.storage.cache.stage(self.weight, spec(), torch.device('cpu'))
        self.assertFalse(self.storage.cache.empty())

    def test_only180_MLP_callbacks_change_original_factory_unchanged(self):
        policy = nn.Module(); policy.text_model = nn.Module(); policy.text_model.layers = nn.ModuleList()
        original_forwards = {}
        for layer in range(60):
            block = nn.Module(); block.mlp = nn.Module(); block.self_attn = nn.Module()
            for name in ['gate_proj', 'up_proj', 'down_proj']:
                linear = nn.Linear(2, 2, bias=False, device='meta', dtype=torch.bfloat16)
                linear.weight.requires_grad_(False); linear._actor_native_marlin_spec = spec(layer, name)
                linear.forward = MethodType(caller.native._native_linear_forward, linear)
                setattr(block.mlp, name, linear)
            # 180 MLP +230 tiny physical nonMLP metadata projections =410.
            for index in range(4 if layer < 50 else 3):
                linear = nn.Linear(2, 2, bias=False, device='meta', dtype=torch.bfloat16)
                linear.weight.requires_grad_(False)
                s = spec(layer); s['stem'] = f'model.language_model.layers.{layer}.self_attn.fixture{index}'
                linear._actor_native_marlin_spec = s
                linear.forward = MethodType(caller.native._native_linear_forward, linear)
                setattr(block.self_attn, f'fixture{index}', linear)
                original_forwards[id(linear)] = linear.forward
            policy.text_model.layers.append(block)
        policy._shared_host_frozen_backing_owner = self.owner
        self.policy = policy
        parameters = {name: id(value) for name, value in policy.named_parameters()}
        result = self.storage.factory.make_policy('never-read-checkpoint')
        selected = caller.original.selected_targets(result)
        self.assertEqual(len(selected), 410)
        self.assertEqual(parameters, {name: id(value) for name, value in result.named_parameters()})
        mlp_count = 0
        for module, s in selected.values():
            if caller.leaf._MLP.fullmatch(s['stem']):
                mlp_count += 1
                self.assertIs(module.forward.__func__.__code__, caller.native._native_linear_forward.__code__)
                self.assertIsNot(module.forward.__func__, caller.native._native_linear_forward)
            else:
                self.assertIs(module.forward, original_forwards[id(module)])
        self.assertEqual(mlp_count, 180)
        self.assertIs(self.storage.factory.init_policy, self.base.init_policy)
        self.assertIs(self.storage.factory.bf16_lora_forward, self.base.bf16_lora_forward)
        self.assertIs(self.storage.uncached_shared_host_factory, self.base)
        self.assertIs(result._shared_host_frozen_backing_owner, self.owner)

    def test_actual_norm_alias_clears_then_restores_before_step(self):
        with caller.backward_scope(self.storage, self.observer):
            self.assertIs(caller.norm.EagerNormReleasedCacheVJP.backward.__globals__, vars(caller.norm))
            self.assertIs(caller.norm.chunked_forward.__globals__, vars(caller.norm))
            self.stage(); caller.norm.clear_native_marlin_gpu_cache()
            self.assertTrue(self.storage.cache.empty())
            with self.assertRaises(ValueError):
                caller.clear_before_step(self.storage)
        caller.clear_before_step(self.storage)
        self.assertNotIn('scope', vars(self.observer))

    def test_profiler_finally_clears_on_success_and_exception(self):
        for failure in (False, True):
            with self.subTest(failure=failure):
                with mock.patch.object(caller.comparison.original.storage, 'workload_bounds', return_value={}):
                    with caller.backward_scope(self.storage, self.observer):
                        if failure:
                            with self.assertRaisesRegex(RuntimeError, 'fixture-failure'):
                                with self.observer.scope({}, True):
                                    self.stage(); raise RuntimeError('fixture-failure')
                        else:
                            with self.observer.scope({}, True):
                                self.stage()
                        self.assertTrue(self.storage.cache.empty())
                        self.assertIsNone(self.observer.profile)

    def test_factory_finally_clears_on_exception_and_retains_backing(self):
        with self.assertRaisesRegex(RuntimeError, 'fixture-failure'):
            with caller.factory_scope(self.storage) as factory:
                self.assertIs(factory, self.storage.factory)
                self.stage(); raise RuntimeError('fixture-failure')
        self.assertTrue(self.storage.cache.empty())
        self.assertEqual(caller.leaf.MLP_DENSE_LIMIT_BYTES, 693633024)

    def test_nested_and_replaced_alias_refusal_cleanup(self):
        with caller.backward_scope(self.storage, self.observer):
            with self.assertRaises(ValueError):
                with caller.backward_scope(self.storage, self.observer):
                    pass
        with self.assertRaises(ValueError):
            with caller.backward_scope(self.storage, self.observer):
                caller.norm.clear_native_marlin_gpu_cache = lambda: None
        self.assertNotIn('scope', vars(self.observer))
        self.observer.scope = lambda *args: None
        try:
            with self.assertRaises(ValueError):
                with caller.backward_scope(self.storage, self.observer):
                    pass
        finally:
            del self.observer.scope


if __name__ == '__main__':
    unittest.main()
