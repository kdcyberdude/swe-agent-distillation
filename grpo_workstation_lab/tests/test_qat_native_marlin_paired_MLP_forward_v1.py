"""Tiny CPU fake-native fixtures; no Marlin/GPU or actual operand payloads."""
import ast
import copy
import gc
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import torch
from torch import nn
from torch.nn import functional as F
import qat_native_marlin_paired_MLP_forward_v1 as candidate
from qat_actor_aligned_gelu_mlp_v1 import actor_aligned_gelu_forward
from qat_recomputed_mlp_policy_v1 import RecomputedMLP


def same_bytes(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and torch.equal(
        left.detach().contiguous().view(torch.uint8), right.detach().contiguous().view(torch.uint8))


class Fixture:
    def __init__(self):
        gen = torch.Generator(device='cpu').manual_seed(73)
        self.weights = {name: (torch.randn(shape, generator=gen) / 4).to(torch.bfloat16)
            for name, shape in (('gate', (16, 8)), ('up', (16, 8)), ('down', (8, 16)))}
        prefix = 'model.language_model.layers.5.mlp.'
        groups = (prefix + 'gate_proj', prefix + 'up_proj')
        self.specs = {name: {'stem': prefix + name + '_proj', 'layer': 5,
            'shape': tuple(weight.shape), 'path': '/CPU_FIXTURE_NOT_CHECKPOINT', 'checkpoint_stat': (1, 2, 3),
            'group_stems': groups if name != 'down' else (prefix + 'down_proj',),
            'group_shape': (32, 8) if name != 'down' else (8, 16),
            'output_slice': (0, 16) if name == 'gate' else (16, 32) if name == 'up' else (0, 8)}
            for name, weight in self.weights.items()}
        self.calls, self.full_refs = [], []

    def fake_native(self, inputs, spec, provider):
        self.calls.append(copy.deepcopy(spec))
        if spec['group_shape'] == (32, 8):
            full = inputs.matmul(torch.cat((self.weights['gate'], self.weights['up'])).t())
        else:
            full = inputs.matmul(self.weights['down'].t())
        self.full_refs.append(weakref.ref(full))
        start, stop = spec['output_slice']
        return full[..., start:stop].contiguous()

    def cache(self):
        return candidate.original.MLPDenseCache('0' * 64)

    def pair(self, cache):
        return candidate.make_paired_gate_up(cache, lambda spec: None)

    def mlp_run(self, enabled, rows):
        cache = self.cache()
        pair = self.pair(cache)
        separate = candidate.original.make_mlp_cached_native_vjp(cache)
        records = []
        fixture = self

        def record(name, value):
            row = {'name': name, 'value': value.detach().clone()}
            records.append(row)
            if value.requires_grad:
                value.register_hook(lambda grad: row.update(cotangent=grad.detach().clone()))
            return value

        class Projection(nn.Module):
            def __init__(self, name):
                super().__init__(); self.name = name

            def forward(self, value):
                return record(self.name, separate.apply(value, fixture.weights[self.name],
                    fixture.specs[self.name], lambda spec: None))

        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_activation='gelu_pytorch_tanh')
                self.hidden_size, self.intermediate_size = 8, 16
                self.gate_proj, self.up_proj, self.down_proj = (Projection(name) for name in ('gate', 'up', 'down'))
                self.act_fn = nn.GELU(approximate='tanh')

            forward = actor_aligned_gelu_forward

        def paired_body(module, inputs):
            gate, up = pair(inputs, fixture.weights['gate'], fixture.weights['up'],
                fixture.specs['gate'], fixture.specs['up'], enabled=True)
            gate, up = record('gate', gate), record('up', up)
            product = (F.gelu(gate.float(), approximate='tanh') * up.float()).to(gate.dtype)
            return module.down_proj(product)

        mlp = RecomputedMLP(Tiny())
        if enabled: mlp._original_forward = paired_body
        gen = torch.Generator(device='cpu').manual_seed(19)
        inputs = (torch.randn((1, rows, 8), generator=gen) / 3).to(torch.bfloat16).requires_grad_()
        dy = (torch.randn(inputs.shape, generator=gen) / 3).to(torch.bfloat16)
        try:
            output = mlp(inputs)
            output.backward(dy)
            active = {name: [row for row in records if row['name'] == name and 'cotangent' in row]
                for name in ('gate', 'up', 'down')}
            return output.detach().clone(), inputs.grad.clone(), active, cache.readout()
        finally:
            cache.clear()
            if not cache.empty(): raise AssertionError('Caller-owned cache did not clear')


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.fixture = Fixture()
        self.precision_before = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        self.contexts = [patch.object(candidate, '_FULL_NATIVE_FORWARD', self.fixture.fake_native),
            patch.dict(candidate.shared._scope, {'shared_native_forward': self.fixture.fake_native})]
        for context in self.contexts: context.start()

    def tearDown(self):
        try:
            for context in reversed(self.contexts): context.stop()
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = self.precision_before

    def test_one_fullgroup_call_vs_two_and_M1_owned_output_lifetime(self):
        f = self.fixture; cache = f.cache(); pair = f.pair(cache)
        inputs = torch.ones((1, 1, 8), dtype=torch.bfloat16, requires_grad=True)
        old = pair(inputs, f.weights['gate'], f.weights['up'], f.specs['gate'], f.specs['up'])
        self.assertEqual(len(f.calls), 2)
        f.calls.clear(); f.full_refs.clear()
        new = pair(inputs, f.weights['gate'], f.weights['up'], f.specs['gate'], f.specs['up'], enabled=True)
        self.assertEqual(len(f.calls), 1); self.assertEqual(f.calls[0]['output_slice'], (0, 32))
        gc.collect(); self.assertTrue(all(ref() is None for ref in f.full_refs))
        self.assertTrue(all(same_bytes(a, b) for a, b in zip(old, new)))
        self.assertTrue(all(value.is_contiguous() and value.untyped_storage().nbytes()
            == value.numel() * value.element_size() for value in new))
        self.assertIsNot(new[0].grad_fn, new[1].grad_fn)
        for value, name in zip(new, ('gate', 'up')):
            self.assertEqual(tuple(value.grad_fn.__dict__), ('_mlp_dense_spec',))
            self.assertEqual(len(value.grad_fn.saved_tensors), 1)
            self.assertEqual(value.grad_fn.saved_tensors[0].device.type, 'cpu')
            self.assertIs(value.grad_fn.saved_tensors[0], f.weights[name])

    def test_original_checkpoint_outputs_cotangents_inputgrad_and_fresh_replay(self):
        f = self.fixture
        old = f.mlp_run(False, 1025)
        old_calls = copy.deepcopy(f.calls); f.calls.clear()
        new = f.mlp_run(True, 1025)
        self.assertTrue(same_bytes(old[0], new[0])); self.assertTrue(same_bytes(old[1], new[1]))
        for name in ('gate', 'up', 'down'):
            self.assertEqual(len(old[2][name]), 2)
            for a, b in zip(old[2][name], new[2][name]):
                self.assertTrue(same_bytes(a['value'], b['value']))
                self.assertTrue(same_bytes(a['cotangent'], b['cotangent']))
        count = lambda rows: sum(row['group_shape'] == (32, 8) for row in rows)
        self.assertEqual(count(old_calls), 2 * count(f.calls))
        self.assertGreater(count(f.calls), 2)  # Fresh checkpoint replay, not output memoization.
        self.assertEqual(old[3]['copy_calls'], new[3]['copy_calls'])
        self.assertEqual(old[3]['hits'], new[3]['hits'])

    def test_no_inputgrad_no_grad_and_unused_branch(self):
        f = self.fixture; pair = f.pair(f.cache())
        inputs = torch.ones((1, 3, 8), dtype=torch.bfloat16)
        args = (f.weights['gate'], f.weights['up'], f.specs['gate'], f.specs['up'])
        for enabled in (False, True):
            inputs = inputs.detach()
            out = pair(inputs, *args, enabled=enabled)
            self.assertTrue(all(not value.requires_grad for value in out))
            with torch.no_grad():
                out = pair(inputs.requires_grad_(), *args, enabled=enabled)
            self.assertTrue(all(not value.requires_grad for value in out))
        gradients = []
        for enabled in (False, True):
            value = inputs.detach().clone().requires_grad_()
            gate, unused = pair(value, *args, enabled=enabled)
            gate.backward(torch.ones_like(gate))
            gradients.append(value.grad)
        self.assertTrue(same_bytes(*gradients))

    def test_wrong_pair_refused_before_native_call(self):
        f = self.fixture; pair = f.pair(f.cache())
        inputs = torch.ones((1, 2, 8), dtype=torch.bfloat16)
        for change in ({'layer': 4}, {'output_slice': (0, 16)}, {'path': 'other'},
                {'group_shape': (16, 8)}, {'group_stems': tuple(reversed(f.specs['up']['group_stems']))}):
            with self.assertRaises(ValueError):
                pair(inputs, f.weights['gate'], f.weights['up'], f.specs['gate'],
                    {**f.specs['up'], **change}, enabled=True)
        self.assertEqual(f.calls, [])

    def test_exact_original_forward_inverse_AST_and_cache_clear_semantics(self):
        actual = copy.deepcopy(candidate._tree)
        actual.body[0].args.args.pop(); actual.body[0].body.pop(0)
        node = next(node for node in ast.walk(actual) if isinstance(node, ast.Return))
        node.value = ast.parse('shared_native_forward(inputs, spec, prepared_provider)', mode='eval').body
        self.assertEqual(ast.dump(actual, include_attributes=False), ast.dump(candidate.shared._forward_tree, include_attributes=False))
        self.assertEqual(candidate._FULL_NATIVE_FORWARD, self.fixture.fake_native)
        cache = self.fixture.cache(); pair = self.fixture.pair(cache)
        original_clear = candidate.shared.native.clear_native_marlin_gpu_cache
        inputs = torch.ones((1, 2, 8), dtype=torch.bfloat16, requires_grad=True)
        gate, up = pair(inputs, self.fixture.weights['gate'], self.fixture.weights['up'],
            self.fixture.specs['gate'], self.fixture.specs['up'], enabled=True)
        (gate.float().sum() + up.float().sum()).backward()
        self.assertEqual(cache.readout()['entries'], 2)
        before = cache.readout(); cache.clear()
        self.assertTrue(cache.empty()); self.assertEqual(cache.copy_calls, before['copy_calls'])
        self.assertIs(candidate.shared.native.clear_native_marlin_gpu_cache, original_clear)
        self.assertFalse(candidate.ENABLED_BY_DEFAULT)


if __name__ == '__main__':
    unittest.main()
