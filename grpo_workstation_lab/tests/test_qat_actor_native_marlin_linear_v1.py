from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import qat_actor_native_marlin_linear_v1 as native
import qat_bf16_recomputed_policy_v18 as factory


class NativeFrozenBaseCPUChecks(unittest.TestCase):
    def tearDown(self):
        native.clear_native_marlin_caches()

    def test_exact_meta_keys_parameters_modules_fused_groups_and_bounds(self):
        policy = factory.make_policy(native.BASE)
        keys = tuple(policy.state_dict()); parameters = {n: id(p) for n, p in policy.named_parameters()}
        modules = {n: id(m) for n, m in policy.named_modules()}
        native.select_native_marlin_base(policy, native.BASE)
        hooked = [m for m in policy.modules() if hasattr(m, '_actor_native_marlin_spec')]
        self.assertEqual(len(hooked), 410)
        self.assertEqual(len(keys), 1053)
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()), 220)
        self.assertEqual(keys, tuple(policy.state_dict()))
        self.assertEqual(parameters, {n: id(p) for n, p in policy.named_parameters()})
        self.assertEqual(modules, {n: id(m) for n, m in policy.named_modules()})
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        q = policy.text_model.layers[0].self_attn.q_proj.base_layer._actor_native_marlin_spec
        k = policy.text_model.layers[0].self_attn.k_proj._actor_native_marlin_spec
        v = policy.text_model.layers[0].self_attn.v_proj.base_layer._actor_native_marlin_spec
        self.assertEqual(q['group_shape'], (16384, 5376))
        self.assertEqual(q['group_stems'], k['group_stems']); self.assertEqual(q['group_stems'], v['group_stems'])
        self.assertEqual([q['output_slice'], k['output_slice'], v['output_slice']], [(0, 8192), (8192, 12288), (12288, 16384)])
        global_q = policy.text_model.layers[5].self_attn.q_proj.base_layer._actor_native_marlin_spec
        self.assertEqual(global_q['group_shape'], (20480, 5376))
        self.assertEqual(global_q['group_stems'][1], global_q['group_stems'][2])
        gate = policy.text_model.layers[0].mlp.gate_proj._actor_native_marlin_spec
        up = policy.text_model.layers[0].mlp.up_proj._actor_native_marlin_spec
        self.assertEqual(gate['group_shape'], (43008, 5376))
        self.assertEqual(gate['group_stems'], up['group_stems'])
        self.assertEqual([gate['output_slice'], up['output_slice']], [(0, 21504), (21504, 43008)])
        self.assertEqual(native.CPU_LIMIT_BYTES, 16535715840)
        self.assertEqual(native.GPU_LAYER_LIMIT_BYTES, 306561024)
        self.assertTrue(all(not isinstance(value, torch.Tensor) for m in hooked for value in m._actor_native_marlin_spec.values()))
        self.assertEqual(native.cache_readout()['GPU_projection_entries'], 0)
        with self.assertRaises(RuntimeError): native.select_native_marlin_base(torch.nn.Linear(2, 2), native.BASE)
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_native_value_return_and_fixed_BF16_input_VJP(self):
        generator = torch.Generator().manual_seed(19)
        weight = torch.randn(7, 5, generator=generator).to(torch.bfloat16)
        x = torch.randn(1, 1031, 5, generator=generator).to(torch.bfloat16).requires_grad_()
        gradient = torch.randn(1, 1031, 7, generator=generator).to(torch.bfloat16)
        value = torch.randn(1, 1031, 7, generator=generator).to(torch.bfloat16)
        flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        try:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            with patch.object(native, '_native_forward', return_value=value):
                output = native.native_marlin_fixed_base(x, weight, {'shape': (7, 5)})
                self.assertTrue(torch.equal(output, value))
                output.backward(gradient)
            reference = x.detach().clone().requires_grad_()
            F.linear(reference, weight).backward(gradient)
            self.assertTrue(torch.equal(x.grad, reference.grad))
            self.assertTrue(torch.isfinite(x.grad).all()); self.assertGreater(x.grad.float().abs().sum().item(), 0)
            self.assertIsNone(weight.grad)
            with patch.object(native, '_native_forward', return_value=value):
                with self.assertRaises(RuntimeError): native.native_marlin_fixed_base(x, weight.requires_grad_(), {'shape': (7, 5)})
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = flag
        self.assertFalse(torch.cuda.is_initialized())

    def test_one_layer_cache_transition_drop_and_byte_bound(self):
        old = (torch.zeros(8, dtype=torch.int32),)
        with patch.object(native, 'GPU_LAYER_LIMIT_BYTES', 64):
            native._cache_current_layer(0, 0, 'qkv', old)
            self.assertEqual(native.cache_readout()['GPU_current_layer_bytes'], 32)
            with self.assertRaises(RuntimeError): native._cache_current_layer(0, 0, 'gate_up', (torch.zeros(9, dtype=torch.int32),))
            native._cache_current_layer(0, 1, 'qkv', old)
            self.assertEqual(set(native._GPU_CACHE[0]['items']), {'qkv'})
            self.assertEqual(native.cache_readout()['GPU_layer_transitions'], 1)
            self.assertEqual(native.cache_readout()['GPU_active_layers'], {'0': 1})
            native.clear_native_marlin_gpu_cache()
            self.assertEqual(native.cache_readout()['GPU_projection_entries'], 0)
        self.assertNotIn('vllm', sys.modules)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
