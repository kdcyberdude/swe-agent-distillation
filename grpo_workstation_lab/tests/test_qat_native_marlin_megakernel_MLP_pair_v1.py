"""Tiny CPU references only; no actual Marlin, Triton runtime or model inputs."""
import ast
import copy
import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import torch
from torch import nn
import qat_native_marlin_megakernel_MLP_pair_v1 as candidate
from qat_recomputed_mlp_policy_v1 import RecomputedMLP
from test_qat_native_marlin_paired_MLP_forward_v1 import Fixture, same_bytes


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())
        self.fixture, self.kernel_calls = Fixture(), []
        self.precision_before = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        def reference(gate, up, gate_weight, up_weight, *, enabled):
            self.assertIs(enabled, True)
            self.kernel_calls.append((gate.clone(), up.clone()))
            return candidate.kernel.input_vjp_pair(gate, up, gate_weight, up_weight, enabled=False)
        self.patches = [patch.object(candidate, '_NATIVE_FORWARD', self.fixture.fake_native),
            patch.object(candidate, '_PAIR_VJP', reference),
            patch.dict(candidate.shared._scope, shared_native_forward=self.fixture.fake_native)]
        for context in self.patches: context.start()

    def tearDown(self):
        for context in reversed(self.patches): context.stop()
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = self.precision_before
        self.assertFalse(torch.cuda.is_initialized())

    def body(self, cache, enabled):
        return candidate.make_megakernel_mlp_forward(cache, lambda spec: None, enabled=enabled)

    def run_mlp(self, enabled):
        f = self.fixture; cache = f.cache(); separate = candidate.original.make_mlp_cached_native_vjp(cache)
        records = {'gate': [], 'up': []}
        class Projection(nn.Module):
            def __init__(self, name):
                super().__init__(); self.name = name
                self.weight = nn.Parameter(f.weights[name], requires_grad=False)
                self._actor_native_marlin_spec = f.specs[name]
            def forward(self, x):
                value = separate.apply(x, self.weight, self._actor_native_marlin_spec, lambda spec: None)
                if self.name in records and value.requires_grad:
                    value.register_hook(lambda grad: records[self.name].append(grad.clone()))
                return value
        class Tiny(nn.Module):
            def __init__(self):
                super().__init__(); self.config = SimpleNamespace(hidden_activation='gelu_pytorch_tanh')
                self.hidden_size, self.intermediate_size = 8, 16
                self.gate_proj, self.up_proj, self.down_proj = (Projection(name) for name in ('gate', 'up', 'down'))
                self.act_fn = nn.GELU(approximate='tanh')
            forward = candidate.actor_aligned_gelu_forward
        module = RecomputedMLP(Tiny()); module._original_forward = self.body(cache, enabled)
        generator = torch.Generator(device='cpu').manual_seed(19)
        x = (torch.randn((1, 1025, 8), generator=generator) / 3).to(torch.bfloat16).requires_grad_()
        upstream = nn.Parameter(torch.eye(8, dtype=torch.bfloat16))
        dy = (torch.randn(x.shape, generator=generator) / 3).to(torch.bfloat16)
        try:
            value = module(x.matmul(upstream)); value.backward(dy)
            self.assertTrue(all(p.grad is None for p in module.parameters()))
            return value.detach().clone(), x.grad.clone(), upstream.grad.clone(), records, cache.readout()
        finally:
            cache.clear(); self.assertTrue(cache.empty())

    def test_original_1025_nonreentrant_forward_cotangents_and_upstream_gradient(self):
        before = self.run_mlp(False); native_calls = copy.deepcopy(self.fixture.calls)
        self.fixture.calls.clear(); after = self.run_mlp(True)
        self.assertTrue(all(same_bytes(a, b) for a, b in zip(before[:3], after[:3])))
        self.assertEqual(len(self.kernel_calls), 2)  # Original1024 chunk and1-token tail.
        for label, index in (('gate', 0), ('up', 1)):
            self.assertEqual(len(before[3][label]), 2)
            self.assertTrue(all(same_bytes(a, b[index].reshape(a.shape))
                for a, b in zip(before[3][label], self.kernel_calls)))
        self.assertEqual(len(native_calls), len(self.fixture.calls))
        self.assertEqual((before[4]['copy_calls'], before[4]['hits']),
            (after[4]['copy_calls'], after[4]['hits']))

    def test_default_original_identity_cpu_ctx_missing_branch_and_clear(self):
        f = self.fixture; cache = f.cache()
        self.assertIs(self.body(cache, False), candidate.actor_aligned_gelu_forward)
        pair = self.body(cache, True).__globals__['_pair']
        x = torch.ones((1, 3, 8), dtype=torch.bfloat16, requires_grad=True)
        args = (f.weights['gate'], f.weights['up'], f.specs['gate'], f.specs['up'])
        gate, up = pair(x, *args)
        self.assertIs(gate.grad_fn, up.grad_fn)
        self.assertEqual(set(gate.grad_fn.__dict__), {'_gate_spec', '_up_spec', '_input_shape'})
        self.assertTrue(all(weight.device.type == 'cpu' for weight in gate.grad_fn.saved_tensors))
        gate.backward(torch.ones_like(gate))
        self.assertTrue(same_bytes(x.grad, torch.ones_like(gate).matmul(f.weights['gate'])))
        self.assertEqual(self.kernel_calls, []); self.assertEqual(cache.readout()['copy_calls'], 1)
        cache.clear(); self.assertTrue(cache.empty())
        with torch.no_grad():
            values = pair(x, *args)
        self.assertTrue(all(not value.requires_grad for value in values))

    def test_saved_cpu_version_wrong_pair_and_higher_order_refuse(self):
        f = self.fixture; pair = self.body(f.cache(), True).__globals__['_pair']
        args = (f.weights['gate'], f.weights['up'], f.specs['gate'], f.specs['up'])
        x = torch.ones((1, 2, 8), dtype=torch.bfloat16, requires_grad=True)
        with self.assertRaises(ValueError):
            pair(x, *args[:-1], {**f.specs['up'], 'layer': 4})
        self.assertEqual(f.calls, [])
        gate, up = pair(x, *args)
        with torch.no_grad(): f.weights['gate'].add_(1)
        with self.assertRaises(RuntimeError): (gate.float().sum() + up.float().sum()).backward()
        fresh = Fixture(); pair = self.body(fresh.cache(), True).__globals__['_pair']
        gate, up = pair(x, fresh.weights['gate'], fresh.weights['up'], fresh.specs['gate'], fresh.specs['up'])
        with self.assertRaises(ValueError):
            torch.autograd.grad(gate.float().sum() + up.float().sum(), x, create_graph=True)
        self.assertEqual(self.kernel_calls, [])

    def test_only_actor_assignment_changes_no_checkpoint_or_release_alias_mutation(self):
        body = self.body(self.fixture.cache(), True)
        # Generated functions use the leaf's filename; recover exact emittedcode
        # through original source and the single required assignment expression.
        original = ast.parse(inspect.getsource(candidate.actor_aligned_gelu_forward))
        expected = copy.deepcopy(original)
        expected.body[0].body[0].value = ast.parse('_pair(inputs, self.gate_proj.weight, self.up_proj.weight, '
            'self.gate_proj._actor_native_marlin_spec, self.up_proj._actor_native_marlin_spec)', mode='eval').body
        ns = {**candidate.actor_aligned_gelu_forward.__globals__, '_pair': body.__globals__['_pair']}
        exec(compile(ast.fix_missing_locations(expected), candidate.__file__, 'exec'), ns)
        self.assertEqual(body.__code__.co_code, ns['actor_aligned_gelu_forward'].__code__.co_code)
        self.assertEqual(body.__code__.co_consts, ns['actor_aligned_gelu_forward'].__code__.co_consts)
        self.assertFalse(candidate.ENABLED_BY_DEFAULT)
        self.assertIs(candidate._NATIVE_FORWARD.__self__, self.fixture)
        self.assertIs(candidate._NATIVE_FORWARD.__func__, Fixture.fake_native)
        self.assertIs(candidate.shared.native.clear_native_marlin_gpu_cache,
            candidate.original.shared.native.clear_native_marlin_gpu_cache)


if __name__ == '__main__': unittest.main()
