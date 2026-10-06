"""Tiny CPU original outer checkpoint and frozen BF16 VJP; no model payload."""
from functools import partial
import os
from pathlib import Path
import sys
from types import FunctionType, MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
import qat_short_outer_checkpoint_MLP_v1 as candidate
import qat_native_marlin_shared_host_mlp_dense_cache_v1 as cached


def exact(a, b):
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
            a.detach().contiguous().reshape(-1).view(torch.uint8), b.detach().contiguous().reshape(-1).view(torch.uint8))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact(value, b[key]) for key, value in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return a == b


class Fixture:
    def __init__(self):
        self.calls, self.weights, self.records = [], {}, []
        self.cache = cached.MLPDenseCache('0' * 64)
        self.vjp = cached.make_mlp_cached_native_vjp(self.cache)
        generator = torch.Generator().manual_seed(19)
        fixture = self

        class Projection(nn.Module):
            def __init__(self, layer, name, shape):
                super().__init__()
                stem = f'model.language_model.layers.{layer}.mlp.{name}_proj'
                self.weight = nn.Parameter((torch.randn(shape, generator=generator) / 4).to(torch.bfloat16),
                    requires_grad=False)
                fixture.weights[stem] = self.weight
                prefix = f'model.language_model.layers.{layer}.mlp.'
                self.spec = {'stem': stem, 'layer': layer, 'shape': shape, 'path': '/TINY_CPU_FIXTURE',
                    'checkpoint_stat': (1, 2, 3), 'group_stems': (prefix+'gate_proj', prefix+'up_proj')
                    if name != 'down' else (stem,), 'group_shape': (32, 8) if name != 'down' else (8, 16),
                    'output_slice': (0, 16) if name == 'gate' else (16, 32) if name == 'up' else (0, 8)}

            def forward(self, x):
                result = fixture.vjp.apply(x, self.weight, self.spec, lambda spec: None)
                if result.requires_grad:
                    result.register_hook(lambda grad: fixture.records.append((self.spec['stem'], grad.clone())))
                return result

        self.layers = []
        for index in range(60):
            original = candidate.Gemma4TextMLP.__new__(candidate.Gemma4TextMLP)
            nn.Module.__init__(original)
            original.config = SimpleNamespace(attention_dropout=0.)
            original.hidden_size, original.intermediate_size = 8, 16
            original.gate_proj, original.up_proj, original.down_proj = (
                Projection(index, name, shape) for name, shape in
                (('gate', (16, 8)), ('up', (16, 8)), ('down', (8, 16))))
            original.act_fn = nn.GELU(approximate='tanh')
            layer = candidate.Gemma4TextDecoderLayer.__new__(candidate.Gemma4TextDecoderLayer)
            nn.Module.__init__(layer)
            layer.mlp = candidate.recomputed.RecomputedMLP(original)
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)

            def body(module, x):
                y = module.mlp(x)
                # Like original post-feedforward norm: its checkpoint saves
                # completed MLP output, so outer replay reaches the whole MLP.
                return checkpoint(lambda value: value * torch.ones((), dtype=value.dtype), y,
                    use_reentrant=False, preserve_rng_state=False)

            layer.forward = MethodType(body, layer)
            self.layers.append(layer)
        self.embedding = nn.Embedding(8, 8).to(torch.bfloat16)
        with torch.no_grad():
            self.embedding.weight.copy_((torch.randn((8, 8), generator=generator) / 4).to(torch.bfloat16))
        self.embedding.requires_grad_(False)
        hook = self.embedding.register_forward_hook(FunctionType(candidate._INPUT_GRAD_CODE, {}))
        self.policy = SimpleNamespace(text_model=SimpleNamespace(training=True, layers=self.layers,
            get_input_embeddings=lambda: self.embedding, _require_grads_hooks=[hook]))
        self.upstream = nn.Linear(8, 8, bias=False).to(torch.bfloat16)
        with torch.no_grad():
            self.upstream.weight.copy_((torch.randn((8, 8), generator=generator) / 4).to(torch.bfloat16))

    def fake_native(self, inputs, spec, provider):
        self.calls.append((spec['layer'], spec['stem'], inputs.shape[-2]))
        weights = torch.cat([self.weights[stem] for stem in spec['group_stems']])
        value = inputs.matmul(weights.t())
        start, stop = spec['output_slice']
        return value[..., start:stop].contiguous()

    def run(self, enabled, length):
        generator = torch.Generator().manual_seed(77)
        ids = torch.randint(0, 8, (1, length), generator=generator)
        dy = (torch.randn((1, length, 8), generator=generator) / 4).to(torch.bfloat16)
        optimizer = torch.optim.AdamW(self.upstream.parameters(), lr=1e-5)
        rng = torch.get_rng_state().clone()
        frozen = {key: value.detach().clone() for key, value in self.weights.items()}
        with patch.dict(cached.shared._scope, {'shared_native_forward': self.fake_native}):
            with candidate.short_outer_checkpoint_mlp_scope(self.policy, [length], enabled=enabled) as row:
                x = self.embedding(ids)
                x.retain_grad()
                y = self.upstream(x)
                for layer in self.layers[:2]:
                    y = layer(y)
                output = y.detach().clone()
                y.backward(dy)
                grad = self.upstream.weight.grad.clone()
                dx = x.grad.clone()
            self.cache.clear()
            assert self.cache.empty() and row['all_original_forwards_restored']
            optimizer.step()
        assert exact(frozen, self.weights) and exact(rng, torch.get_rng_state())
        return output, dx, grad, self.upstream.weight.detach().clone(), optimizer.state_dict(), self.records, row


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.precision = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    def tearDown(self):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = self.precision
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_outer_original_BF16_VJP_raw_state_RNG_and_three_to_two_FW(self):
        for length in (512, 1024, 1025):
            before, after = Fixture(), Fixture()
            old, new = before.run(False, length), after.run(True, length)
            self.assertTrue(exact(old[:6], new[:6]))
            chunks = (length + 1023) // 1024
            self.assertEqual(len(before.calls), 2 * chunks * 3 * 3)
            self.assertEqual(len(after.calls), 2 * chunks * 3 * 2)
            self.assertTrue(new[6]['closed'])
            self.assertTrue(all('forward' not in vars(layer.mlp) for layer in after.layers))

    def test_bad_late_layer_length_hook_and_partial_refuse_before_any_binding(self):
        f = Fixture()
        for change in ('late', 'length', 'hook', 'reentrant', 'math', 'dropout'):
            with self.subTest(change=change):
                g = Fixture(); length = 1024
                if change == 'late': g.layers[-1].gradient_checkpointing = False
                if change == 'length': length = 8768
                if change == 'hook': g.policy.text_model._require_grads_hooks = []
                if change == 'reentrant': g.layers[-1]._gradient_checkpointing_func = partial(checkpoint, use_reentrant=True)
                if change == 'math': g.layers[-1].mlp._original_forward = lambda self, x: x
                if change == 'dropout': g.layers[-1].mlp.config.attention_dropout = .1
                with self.assertRaises(ValueError):
                    with candidate.short_outer_checkpoint_mlp_scope(g.policy, [length], enabled=True): pass
                self.assertTrue(all('forward' not in vars(layer.mlp) for layer in g.layers))
        with torch.no_grad(), self.assertRaises(ValueError):
            with candidate.short_outer_checkpoint_mlp_scope(f.policy, [1024], enabled=True): pass
        with candidate.short_outer_checkpoint_mlp_scope(None, None) as row: pass
        self.assertTrue(row['closed']); self.assertFalse(row['enabled'])

    def test_forward_and_backward_exception_restore_all_instance_bindings(self):
        for during_backward in (False, True):
            f = Fixture()
            with patch.dict(cached.shared._scope, {'shared_native_forward': f.fake_native}):
                with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
                    with candidate.short_outer_checkpoint_mlp_scope(f.policy, [2], enabled=True) as row:
                        x = torch.ones((1, 2, 8), dtype=torch.bfloat16, requires_grad=True)
                        y = f.layers[0](x)
                        if during_backward:
                            y.register_hook(lambda grad: (_ for _ in ()).throw(RuntimeError('fixture failure')))
                            y.backward(torch.ones_like(y))
                        else: raise RuntimeError('fixture failure')
            f.cache.clear()
            self.assertTrue(row['closed'] and row['all_original_forwards_restored'])
            self.assertIsNone(candidate._ACTIVE)

    def test_exact_FSDP_dynamic_composition_and_unknown_subclass_refusal(self):
        f = Fixture()
        cls = type('FSDPGemma4TextDecoderLayer', (candidate.FSDPModule, candidate.Gemma4TextDecoderLayer), {})
        for layer in f.layers:
            layer.__class__ = cls
        with patch.dict(candidate.get_cls_to_fsdp_cls(), {candidate.Gemma4TextDecoderLayer: cls}):
            with candidate.short_outer_checkpoint_mlp_scope(f.policy, [1024], enabled=True):
                self.assertTrue(all(layer.mlp.forward.__func__ is candidate._CHUNK_FORWARD for layer in f.layers))
        f.layers[-1].__class__ = type('Unrecognized', (candidate.Gemma4TextDecoderLayer,), {})
        with self.assertRaises(ValueError):
            with candidate.short_outer_checkpoint_mlp_scope(f.policy, [1024], enabled=True): pass
        self.assertTrue(all('forward' not in vars(layer.mlp) for layer in f.layers))


if __name__ == '__main__':
    unittest.main()
