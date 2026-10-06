from pathlib import Path
import functools
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import qat_actor_native_marlin_linear_v3 as geometry
import qat_bf16_recomputed_policy_v19 as factory
from qat_recomputed_mlp_policy_v1 import RecomputedMLP

REGISTRY = geometry.native.ROOT / 'grpo_workstation_lab/reports/k6_native_marlin_actual_segment_registry_v2.json'


class NativeGeometryCPUChecks(unittest.TestCase):
    def setUp(self):
        self.flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    def tearDown(self):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = self.flag
        self.assertIsNone(geometry._CONTEXT.get())
        self.assertFalse(torch.cuda.is_initialized())

    def test_real_meta_scope_registry_and_explicit_capacity_only(self):
        policy = factory.make_policy(geometry.native.BASE)
        keys = tuple(policy.state_dict()); ids = {n: id(p) for n, p in policy.named_parameters()}
        modules = {n: id(m) for n, m in policy.named_modules()}
        geometry.select_native_marlin_geometry(policy, geometry.native.BASE, REGISTRY)
        self.assertEqual(len(keys), 1053)
        self.assertEqual(keys, tuple(policy.state_dict()))
        self.assertEqual(ids, {n: id(p) for n, p in policy.named_parameters()})
        self.assertEqual(modules, {n: id(m) for n, m in policy.named_modules()})
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()), 220)
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        self.assertEqual(sum(m.forward.__func__ is geometry._geometry_native_linear_forward
            for m in policy.modules() if hasattr(m, '_actor_native_marlin_spec')), 410)
        self.assertEqual(sum(type(m) is RecomputedMLP and m.forward.__func__ is geometry._geometry_chunk_forward
            for m in policy.modules()), 60)
        self.assertEqual(len(policy._native_geometry_registry), 262)
        with self.assertRaisesRegex(RuntimeError, 'Unknown token sequence'):
            policy(torch.tensor([[999, 998]], dtype=torch.long))
        self.assertEqual(len(policy._native_geometry_registry), 262)
        geometry.bind_native_marlin_capacity_context(policy)
        ids = [i % 256 + 42 for i in range(32768)]; ids[0] = 2
        for values in (ids, ids[:-1]):
            row = policy._native_geometry_registry[geometry.token_fingerprint(values)]
            self.assertEqual((row['input_tokens'], row['sequence_tokens']), (16384, len(values)))
            self.assertEqual(row['scope'], 'explicit_synthetic_capacity32768')
        self.assertEqual(len(policy._native_geometry_registry), 264)
        with self.assertRaises(RuntimeError): geometry.bind_native_marlin_capacity_context(policy)
        self.assertEqual(geometry.native.cache_readout()['GPU_projection_entries'], 0)

    def test_native_value_full_input_VJP_one_saved_weight_independent_of_decode_rows(self):
        weight = torch.tensor([[1, 2], [3, -1], [.5, .25]], dtype=torch.bfloat16)
        spec = {'shape': (3, 2)}
        for count in (5, 1031):
            x = torch.arange(count * 2, dtype=torch.float32).reshape(1, count, 2).div(100).to(torch.bfloat16).requires_grad_()
            metadata = {'input_tokens': 2, 'sequence_tokens': count}
            calls, packed = [], []
            def fake_native(part, actual_spec):
                self.assertIs(actual_spec, spec); calls.append(part.shape[1])
                return F.linear(part, weight)
            def pack(value):
                packed.append((tuple(value.shape), value.numel() * value.element_size()))
                return value.clone()
            with patch.object(geometry.native, '_native_forward', side_effect=fake_native):
                with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
                    y = geometry.GeometryNativeMarlinFixedBase.apply(x, weight, spec, metadata, 0)
                self.assertTrue(torch.equal(y, F.linear(x.detach(), weight)))
                dy = torch.ones_like(y); y.backward(dy)
            reference = x.detach().clone().requires_grad_(); F.linear(reference, weight).backward(dy)
            self.assertTrue(torch.equal(x.grad, reference.grad))
            self.assertEqual(calls, [2] + [8] * ((count - 2 + 7) // 8))
            self.assertEqual(packed, [((3, 2), 12)])
            self.assertIsNone(weight.grad)
            self.assertTrue(torch.isfinite(x.grad).all()); self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_MLP_checkpoint_captures_chunk_offset_for_allocated_down_input(self):
        module = RecomputedMLP.__new__(RecomputedMLP); torch.nn.Module.__init__(module)
        weight = torch.tensor([[1, 2], [-1, .5]], dtype=torch.bfloat16)
        projection = SimpleNamespace(weight=weight, bias=None, _actor_native_marlin_spec={'shape': (2, 2)})
        offsets, calls = [], []
        def original(self, part):
            offsets.append(geometry._CONTEXT.get()[1])
            activated = part.sin()  # New storage, as the real MLP down input has.
            return geometry._geometry_native_linear_forward(projection, activated)
        module._original_forward = original
        def fake_native(part, spec):
            calls.append((geometry._CONTEXT.get()[1], part.shape[1]))
            return F.linear(part, weight)
        x = torch.linspace(-1, 1, 2062).reshape(1, 1031, 2).to(torch.bfloat16).requires_grad_()
        metadata = {'input_tokens': 1026, 'sequence_tokens': 1031}
        with patch.object(geometry.native, '_native_forward', side_effect=fake_native):
            with geometry.geometry_scope(metadata, 0): y = geometry._geometry_chunk_forward(module, x)
            self.assertIsNone(geometry._CONTEXT.get())
            y.backward(torch.ones_like(y))
        self.assertTrue({0, 1024}.issubset(set(offsets)))
        self.assertTrue(all(offset in (0, 1024) for offset in offsets))
        self.assertIn((1024, 1024), calls); self.assertIn((1024, 8), calls)
        reference = x.detach().clone().requires_grad_(); F.linear(reference.sin(), weight).backward(torch.ones_like(y))
        self.assertTrue(torch.equal(x.grad, reference.grad))

    def test_two_policy_forwards_then_first_backward_and_exception_cleanup(self):
        seen = []
        layer = SimpleNamespace(_gradient_checkpointing_func=functools.partial(checkpoint,
            use_reentrant=False, preserve_rng_state=False))
        metadata_a = {'input_tokens': 1, 'sequence_tokens': 2}
        metadata_b = {'input_tokens': 2, 'sequence_tokens': 3}
        ids_a, ids_b = torch.tensor([[2, 7]]), torch.tensor([[2, 8, 9]])
        policy = SimpleNamespace(text_model=SimpleNamespace(layers=[layer]), _native_geometry_registry={
            geometry.token_fingerprint(ids_a.reshape(-1).tolist()): metadata_a,
            geometry.token_fingerprint(ids_b.reshape(-1).tolist()): metadata_b})
        def function(x):
            metadata, offset = geometry._CONTEXT.get(); seen.append((metadata['sequence_tokens'], offset))
            return x.sin().cos()
        policy._native_geometry_original_forward = lambda ids, x: layer._gradient_checkpointing_func(function, x)
        x_a = torch.randn(7, requires_grad=True); x_b = torch.randn(7, requires_grad=True)
        y_a = geometry._geometry_policy_forward(policy, ids_a, x_a)
        y_b = geometry._geometry_policy_forward(policy, ids_b, x_b)
        self.assertIsNone(geometry._CONTEXT.get()); seen.clear()
        y_a.sum().backward()
        self.assertEqual(set(seen), {(2, 0)})
        self.assertIsNone(x_b.grad); self.assertIsNone(geometry._CONTEXT.get())
        seen.clear(); y_b.sum().backward(); self.assertEqual(set(seen), {(3, 0)})
        def fail(ids, x):
            with geometry.geometry_scope(metadata_a, 1): raise ValueError('expected')
        policy._native_geometry_original_forward = fail
        with self.assertRaisesRegex(ValueError, 'expected'): geometry._geometry_policy_forward(policy, ids_a, x_a)
        self.assertIsNone(geometry._CONTEXT.get())


if __name__ == '__main__': unittest.main()
