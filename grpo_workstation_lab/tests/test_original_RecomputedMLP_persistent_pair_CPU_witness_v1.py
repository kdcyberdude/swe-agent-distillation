"""Tiny CPU witness for original MLP cotangents and the disabled pair reference."""

import sys
import unittest
from pathlib import Path
from types import FunctionType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))

import torch
from torch import nn
from torch.nn import functional as F

import persistent_MLP_input_vjp_megakernel_v1 as pair
import qat_actor_native_marlin_linear_v4 as native
from qat_actor_aligned_gelu_mlp_v1 import actor_aligned_gelu_forward
from qat_recomputed_mlp_policy_v1 import RecomputedMLP


def same_bytes(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype
        and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def witness(rows):
    """Use original native autograd code with only its CUDA FW replaced by tiny CPU data."""
    generator = torch.Generator().manual_seed(73 + rows)
    weights = {name: (torch.randn(shape, generator=generator) / 4).to(torch.bfloat16)
        for name, shape in [('gate', (16, 8)), ('up', (16, 8)), ('down', (8, 16))]}
    inputs = (torch.randn((1, rows, 8), generator=generator) / 3).to(torch.bfloat16).requires_grad_()
    dy = (torch.randn(inputs.shape, generator=generator) / 3).to(torch.bfloat16)
    records, events = [], []

    def fake_forward(value, spec):
        return value.matmul(weights[spec['fixture_name']].t())

    # FunctionType keeps the original forward bytecode/closure/defaults and
    # changes only _native_forward in a private fixture globals dictionary.
    original = native.NativeMarlinFixedBase.forward
    forward = FunctionType(original.__code__, {**original.__globals__, '_native_forward': fake_forward},
        original.__name__, original.__defaults__, original.__closure__)
    forward.__kwdefaults__ = original.__kwdefaults__
    fixture_native = type('FixtureNativeOriginalVJP', (torch.autograd.Function,), {
        'forward': staticmethod(forward), 'backward': staticmethod(native.NativeMarlinFixedBase.backward)})

    class Projection(nn.Module):
        def __init__(self, name):
            super().__init__()
            self.name = name
            self.register_buffer('weight', weights[name])

        def forward(self, value):
            record = {'name': self.name, 'inputs': value.detach().clone()}
            output = fixture_native.apply(value, self.weight,
                {'shape': tuple(self.weight.shape), 'fixture_name': self.name})
            record['output'] = output.detach().clone()
            records.append(record)

            def capture(gradient):
                record['cotangent'] = gradient.detach().clone()
                events.append(self.name)

            if output.requires_grad:
                output.register_hook(capture)
            return output

    class TinyOriginal(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_activation='gelu_pytorch_tanh')
            self.hidden_size, self.intermediate_size = 8, 16
            self.gate_proj, self.up_proj, self.down_proj = (Projection(name) for name in ['gate', 'up', 'down'])
            self.act_fn = nn.GELU(approximate='tanh')

        forward = actor_aligned_gelu_forward

    mlp = RecomputedMLP(TinyOriginal())
    output = mlp(inputs)
    output.backward(dy)
    # Recomputed forwards have no cotangent hook fired: use the original graph
    # records only and preserve their original token-chunk order.
    active = {name: [record for record in records if record['name'] == name and 'cotangent' in record]
        for name in ['gate', 'up', 'down']}
    chunks = list(inputs.detach().split(1024, dim=-2))
    dy_chunks = list(dy.split(1024, dim=-2))
    assert all(len(value) == len(chunks) for value in active.values())
    expected_outputs, expected_inputs = [], []
    for index, (value, cotangent) in enumerate(zip(chunks, dy_chunks)):
        gate, up, down = (active[name][index] for name in ['gate', 'up', 'down'])
        expected_gate, expected_up = value.matmul(weights['gate'].t()), value.matmul(weights['up'].t())
        product = (F.gelu(expected_gate.float(), approximate='tanh') * expected_up.float()).to(torch.bfloat16)
        assert same_bytes(gate['output'], expected_gate) and same_bytes(up['output'], expected_up)
        assert same_bytes(down['inputs'], product) and same_bytes(down['cotangent'], cotangent)
        dproduct = cotangent.reshape(-1, 8).matmul(weights['down']).reshape_as(product)
        dgate = torch.ops.aten.gelu_backward(dproduct.float() * expected_up.float(),
            expected_gate.float(), approximate='tanh').to(torch.bfloat16)
        dup = (dproduct.float() * F.gelu(expected_gate.float(), approximate='tanh')).to(torch.bfloat16)
        assert same_bytes(gate['cotangent'], dgate) and same_bytes(up['cotangent'], dup)
        dxgate, dxup, dxsum, profile = pair.input_vjp_pair(dgate.reshape(-1, 16).contiguous(),
            dup.reshape(-1, 16).contiguous(), weights['gate'], weights['up'])
        assert profile['mode'] == 'original_torch' and profile['persistent_compute_launches'] == 0
        assert same_bytes(dxgate, dgate.reshape(-1, 16).matmul(weights['gate']))
        assert same_bytes(dxup, dup.reshape(-1, 16).matmul(weights['up']))
        assert same_bytes(dxsum, dxup + dxgate)
        expected_inputs.append(dxsum.reshape_as(value))
        expected_outputs.append(product.matmul(weights['down'].t()))
    assert same_bytes(output.detach(), torch.cat(expected_outputs, dim=-2))
    assert same_bytes(inputs.grad, torch.cat(expected_inputs, dim=-2))
    assert fixture_native.forward.__code__ is native.NativeMarlinFixedBase.forward.__code__
    assert fixture_native.backward is native.NativeMarlinFixedBase.backward
    return {'rows': rows, 'chunk_rows': [value.shape[-2] for value in chunks],
        'BF16_gate_up_cotangents_exact': True, 'original_FP32_GELU_product_exact': True,
        'both_separately_rounded_dense_VJPs_exact': True, 'actual_input_gradient_pair_sum_bytes_exact': True,
        'reverse_operand_pair_sum_bytes_exact_in_this_fixture': True,
        'original_cotangent_geometry': {name: [{'shape': list(record['cotangent'].shape),
            'stride': list(record['cotangent'].stride()), 'dtype': str(record['cotangent'].dtype),
            'contiguous': record['cotangent'].is_contiguous()} for record in active[name]]
            for name in ['gate', 'up', 'down']},
        'CPU_output_hook_order': events, 'persistent_compute_launches': 0}


class OriginalPairWitness(unittest.TestCase):
    def test_original_chunks_and_actual_tail_sizes(self):
        self.assertFalse(torch.cuda.is_initialized())
        saved = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        try:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            self.results = [witness(rows) for rows in (1, 1024, 1025, 1561, 8767)]
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = saved
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
