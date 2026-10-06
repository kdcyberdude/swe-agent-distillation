"""One-layer CPU cache eviction and unchanged native19 arithmetic, CPU only."""
import ast
from pathlib import Path
import sys
import unittest
import weakref

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB/'adapters'))
import qat_actor_native_marlin_linear_v1 as old
import qat_actor_native_marlin_linear_v4 as current
import qat_bf16_recomputed_policy_v18 as plain
import qat_bf16_recomputed_policy_v22 as factory


class Cache22CPUChecks(unittest.TestCase):
    def tearDown(self): current.clear_native_marlin_caches()

    def test_meta_selector_parameter_module_keys_and_group_bounds(self):
        policy = plain.make_policy(current.BASE)
        keys = tuple(policy.state_dict()); params = {n: id(p) for n,p in policy.named_parameters()}
        modules = {n: id(m) for n,m in policy.named_modules()}
        current.select_native_marlin_base(policy, current.BASE)
        self.assertEqual(tuple(policy.state_dict()), keys); self.assertEqual(len(keys), 1053)
        self.assertEqual({n: id(p) for n,p in policy.named_parameters()}, params)
        self.assertEqual({n: id(m) for n,m in policy.named_modules()}, modules)
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()), 220)
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        hooks = [m for m in policy.modules() if hasattr(m, '_actor_native_marlin_spec')]
        self.assertEqual(len(hooks), 410)
        groups = {m._actor_native_marlin_spec['group_stems']: m._actor_native_marlin_spec for m in hooks}
        self.assertEqual(len(groups), 240)
        self.assertEqual(sum(len(g)==3 for g in groups), 60)
        self.assertEqual(sum(len(g)==2 for g in groups), 60)
        layers = [sum(s['group_shape'][0]*s['group_shape'][1]*9//16
            for s in groups.values() if s['layer']==i) for i in range(60)]
        self.assertEqual(sum(layers), 16535715840); self.assertEqual(max(layers), 306561024)
        self.assertEqual(current.CPU_LIMIT_BYTES, max(layers))
        self.assertEqual(current.GPU_LAYER_LIMIT_BYTES, max(layers))
        self.assertEqual(sum(getattr(m, '_grpo_actor_preweight_bf16', False) for m in policy.modules()), 361)
        self.assertEqual(sum(getattr(m, '_grpo_actor_v_rsqrt', False) for m in policy.modules()), 60)
        self.assertIs(factory.init_policy, plain.init_policy)
        self.assertFalse(torch.cuda.is_initialized())

    def test_CPU_cache_zero_one_zero_and_evicted_storage_released(self):
        self.assertEqual(current.cache_readout()['CPU_projection_entries'], 0)
        current._current_layer(0, 0)
        tensor = torch.zeros(8, dtype=torch.int32); ref = weakref.ref(tensor)
        current._CPU_CACHE['layer0'] = (tensor,)
        current._METRICS['CPU_prepared_bytes'] = 32
        del tensor
        self.assertEqual(current.cache_readout()['CPU_projection_entries'], 1)
        current._current_layer(0, 1)
        self.assertIsNone(ref())
        self.assertEqual(current.cache_readout()['CPU_projection_entries'], 0)
        self.assertEqual(current.cache_readout()['CPU_prepared_bytes'], 0)
        self.assertEqual(current.cache_readout()['CPU_layer_evictions'], 1)
        self.assertEqual(current.cache_readout()['GPU_active_layers'], {'0': 1})
        current.clear_native_marlin_caches()
        self.assertEqual(current.cache_readout()['CPU_cache_scope'], 'one_current_layer')
        self.assertEqual(current.cache_readout()['GPU_projection_entries'], 0)

    def test_native_output_input_VJP_and_groups_source_unchanged(self):
        def nodes(module):
            return {n.name: n for n in ast.parse(Path(module.__file__).read_text()).body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        before, after = nodes(old), nodes(current)
        for name in ('_native_forward', 'NativeMarlinFixedBase', 'native_marlin_fixed_base', '_native_linear_forward'):
            self.assertEqual(ast.dump(before[name], include_attributes=False),
                ast.dump(after[name], include_attributes=False), name)
        self.assertNotIn('vllm', sys.modules)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main(verbosity=2)
