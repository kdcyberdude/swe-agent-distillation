"""CPU math and storage-interface fixtures; no native CUDA or backing proof."""
import ast
import copy
from contextlib import contextmanager
import gc
import inspect
import os
from pathlib import Path
import sys
import textwrap
import unittest
from unittest.mock import patch
import weakref

import torch
from torch.nn import functional as F

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import qat_native_marlin_shared_host_dense_vjp_v1 as candidate
import qat_actor_eager_native_norm_forward_v2 as norms
native = candidate.native


@contextmanager
def reduction_setting(value):
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = value
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


class SharedDensePrototype(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_inverse_AST_preserves_original_numeric_forward_and_VJP(self):
        forward = copy.deepcopy(candidate._forward_tree)
        forward.body[0].name = 'forward'
        forward.body[0].args.args.pop()
        del forward.body[0].body[0]
        for node in ast.walk(forward):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'shared_native_forward':
                node.func.id = '_native_forward'; node.args.pop()
        original = ast.parse(textwrap.dedent(inspect.getsource(native.NativeMarlinFixedBase.forward)))
        original.body[0].decorator_list = []
        self.assertEqual(ast.dump(forward, include_attributes=False), ast.dump(original, include_attributes=False))
        backward = copy.deepcopy(candidate._backward_tree)
        backward.body[0].name = 'backward'
        backward.body[0].body = [node for node in backward.body[0].body
            if not (isinstance(node, ast.Assign) and ast.unparse(node) == 'weight = stage_dense_operand(weight, grad_output)')]
        for node in ast.walk(backward):
            if isinstance(node, ast.Return): node.value.elts.pop()
        original = ast.parse(textwrap.dedent(inspect.getsource(native.NativeMarlinFixedBase.backward)))
        original.body[0].decorator_list = []
        self.assertEqual(ast.dump(backward, include_attributes=False), ast.dump(original, include_attributes=False))
        self.assertIs(norms.clear_native_marlin_gpu_cache, native.clear_native_marlin_gpu_cache)

    def test_numeric_native_function_is_reused_with_only_storage_lookup(self):
        calls = []
        def constructor(code, namespace, **kwargs):
            calls.append((code, namespace, kwargs))
            return lambda inputs, spec: 'CPU_CONSTRUCTION_SENTINEL'
        with patch.object(candidate, 'FunctionType', side_effect=constructor):
            self.assertEqual(candidate.shared_native_forward(object(), {}, lambda spec: None), 'CPU_CONSTRUCTION_SENTINEL')
        code, namespace, _ = calls[0]
        self.assertIs(code, native._native_forward.__code__)
        for name, value in native.__dict__.items():
            if name != '_native_prepared': self.assertIs(namespace[name], value)

    def test_CPU_BF16_full_VJP_and_nonzero_LoRA_gradients_exact_with_saved_hooks(self):
        generator = torch.Generator().manual_seed(31)
        values = [torch.randn(shape, generator=generator).to(torch.bfloat16)
            for shape in ((2, 7, 8), (12, 8), (3, 8), (12, 3), (2, 7, 12))]
        def run(shared, hooks):
            x, weight, a, b, dy = [value.clone() for value in values]
            for value in (x, a, b): value.requires_grad_()
            spec = {'shape': tuple(weight.shape)}
            with patch.dict(native.__dict__, {'_native_forward': lambda inputs, selected: F.linear(inputs, weight)}), \
                    patch.dict(candidate._scope, {'shared_native_forward': lambda inputs, selected, provider: F.linear(inputs, weight)}), \
                    reduction_setting(False):
                with torch.autograd.graph.save_on_cpu() if hooks else torch.enable_grad():
                    base = candidate.native_marlin_shared_host_dense_vjp(x, weight, spec, None) if shared \
                        else native.native_marlin_fixed_base(x, weight, spec)
                    output = base + F.linear(F.linear(x, a), b) * .5
                gradients = torch.autograd.grad(output, (x, a, b), dy)
            return [output.detach(), *gradients]
        for hooks in (False, True):
            original, shared = run(False, hooks), run(True, hooks)
            for left, right in zip(original, shared):
                self.assertTrue(torch.equal(left.view(torch.uint8), right.view(torch.uint8)))
                self.assertTrue(torch.isfinite(right).all())

    def test_saved_tensor_lifetime_and_ordinary_mutation_guard(self):
        x = torch.ones(2, 8, dtype=torch.bfloat16, requires_grad=True)
        weight = torch.eye(8, dtype=torch.bfloat16)
        reference = weakref.ref(weight)
        with patch.dict(candidate._scope, {'shared_native_forward': lambda inputs, spec, provider: inputs.clone()}), \
                reduction_setting(False):
            output = candidate.native_marlin_shared_host_dense_vjp(x, weight, {'shape': (8, 8)}, None)
            del weight; gc.collect()
            self.assertIsNotNone(reference())
            output.sum().backward(); gc.collect()
            self.assertIsNone(reference())
            weight = torch.eye(8, dtype=torch.bfloat16)
            output = candidate.native_marlin_shared_host_dense_vjp(x, weight, {'shape': (8, 8)}, None)
            weight.add_(1)
            with self.assertRaisesRegex(RuntimeError, 'modified'):
                output.sum().backward()

    def test_saved_CPU_hook_alias_requires_external_OS_immutability(self):
        x = torch.ones(2, 8, dtype=torch.bfloat16, requires_grad=True)
        weight = torch.eye(8, dtype=torch.bfloat16)
        with patch.dict(candidate._scope, {'shared_native_forward': lambda inputs, spec, provider: inputs.clone()}), \
                reduction_setting(False):
            with torch.autograd.graph.save_on_cpu():
                output = candidate.native_marlin_shared_host_dense_vjp(x, weight, {'shape': (8, 8)}, None)
            weight.add_(1)  # Deliberately mutable CPU fixture, never an admissible backing.
            gradient = torch.autograd.grad(output.sum(), x)[0]
        self.assertFalse(torch.equal(gradient, torch.ones_like(x)))
        self.assertTrue(torch.equal(gradient, torch.full_like(x, 9)))

    def test_invalid_dense_layout_dtype_and_reduction_are_refused(self):
        for weight in (torch.ones(8, 8), torch.ones(8, 8, dtype=torch.bfloat16).t(),
                       torch.ones(8, 8, dtype=torch.bfloat16, requires_grad=True),
                       torch.empty(8, 8, dtype=torch.bfloat16, device='meta')):
            with self.assertRaises(RuntimeError): candidate.require_cpu_dense(weight)
        x = torch.ones(2, 8, dtype=torch.bfloat16, requires_grad=True)
        weight = torch.eye(8, dtype=torch.bfloat16)
        with patch.dict(candidate._scope, {'shared_native_forward': lambda inputs, spec, provider: inputs.clone()}), \
                reduction_setting(True):
            output = candidate.native_marlin_shared_host_dense_vjp(x, weight, {'shape': (8, 8)}, None)
            with self.assertRaisesRegex(RuntimeError, 'False reduction'):
                output.sum().backward()

    def test_original_GPU_cache_and_norm_release_with_CPU_transport_fixture(self):
        spec = {'path': 'CPU_ONLY_NONEXISTENT', 'checkpoint_stat': (1, 2, 3, 4),
            'group_stems': ('CPU_ONLY_GROUP0',), 'group_shape': (64, 64), 'layer': 0}
        q = torch.zeros(4, 128, dtype=torch.int32)
        scales = torch.ones(2, 64, dtype=torch.bfloat16)
        provider = unittest.mock.Mock(return_value=(q, scales))
        actual_to = torch.Tensor.to
        def CPU_transport(tensor, *args, **kwargs):
            device = args[0] if args else kwargs.get('device')
            if isinstance(device, torch.device) and device.type == 'cuda': return tensor
            return actual_to(tensor, *args, **kwargs)
        with patch.dict(native._CPU_CACHE, {}, clear=True), patch.dict(native._GPU_CACHE, {}, clear=True), \
                patch.dict(native._METRICS, dict.fromkeys(native._METRICS, 0), clear=True), \
                patch.object(native, 'checkpoint_stat', return_value=spec['checkpoint_stat']), \
                patch.object(torch.Tensor, 'to', CPU_transport):
            first = candidate.shared_native_prepared(spec, torch.device('cuda', 0), provider)
            self.assertIs(candidate.shared_native_prepared(spec, torch.device('cuda', 0), provider), first)
            self.assertEqual(provider.call_count, 1)
            self.assertFalse(native._CPU_CACHE)
            self.assertEqual(native._METRICS['CPU_prepared_bytes'], 0)
            norms.clear_native_marlin_gpu_cache()
            self.assertFalse(native._GPU_CACHE)
            candidate.shared_native_prepared(spec, torch.device('cuda', 0), provider)
            self.assertEqual(provider.call_count, 2)
            norms.clear_native_marlin_gpu_cache()
            with self.assertRaisesRegex(ValueError, 'CPU_PROVIDER_FAILURE'):
                candidate.shared_native_prepared(spec, torch.device('cuda', 0),
                    unittest.mock.Mock(side_effect=ValueError('CPU_PROVIDER_FAILURE')))
            self.assertFalse(native._GPU_CACHE[0]['items'])
            norms.clear_native_marlin_gpu_cache()
            with self.assertRaisesRegex(RuntimeError, 'dtype/layout/count'):
                candidate.shared_native_prepared(spec, torch.device('cuda', 0), lambda selected: (q, scales.float()))
            self.assertFalse(native._GPU_CACHE[0]['items'])
            native._CPU_CACHE['CPU_ONLY_FORBIDDEN_PRIVATE'] = (q, scales)
            with self.assertRaisesRegex(RuntimeError, 'private packed'):
                candidate.shared_native_prepared(spec, torch.device('cuda', 0), provider)


if __name__ == '__main__':
    unittest.main()
