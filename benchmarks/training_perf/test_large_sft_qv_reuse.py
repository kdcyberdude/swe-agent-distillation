from types import MethodType, SimpleNamespace

import torch

from benchmarks.training_perf import large_sft_qv_reuse as qv
from benchmarks.training_perf.test_large_sft_projection_reuse import Input, native_fixture


def policy(native, spec, inputs, *, mutate=False):
    modules = []
    for index in range(50):
        module = SimpleNamespace(layer_idx=index, v_proj=object())
        def forward(self):
            query = {**spec, 'layer': self.layer_idx, 'stem': 'q.q_proj',
                     'group_shape': (16384, 5376), 'output_slice': (0, 8192)}
            value = {**query, 'stem': 'q.v_proj', 'output_slice': (12288, 16384)}
            q = native._native_forward(inputs, query)
            # Model split() builds new view objects over the original input.
            other = Input()
            other.value = inputs.value.view_as(inputs.value)
            if mutate:
                other.value.add_(1)
            v = native._native_forward(other, value)
            return q, v
        module.forward = MethodType(forward, module)
        modules.append(module)
    return SimpleNamespace(text_model=SimpleNamespace(layers=[SimpleNamespace(self_attn=m) for m in modules])), modules


def test_local_v_uses_exact_q_gemm_sibling_across_distinct_input_views(native_fixture):
    _, native, spec, expected, calls = native_fixture
    inputs = Input()
    model, modules = policy(native, spec, inputs)
    original = native._native_forward
    with qv.binding(model, native, enabled=True) as stats:
        query, value = modules[0].forward()
    torch.testing.assert_close(query, expected[..., :8192], rtol=0, atol=0)
    torch.testing.assert_close(value, expected[..., 12288:16384], rtol=0, atol=0)
    assert calls == ['gemm'] and stats['hits'] == 1 and stats['restored']
    assert native._native_forward is original


def test_mutated_input_falls_back_to_native_gemm(native_fixture):
    _, native, spec, _, calls = native_fixture
    inputs = Input()
    model, modules = policy(native, spec, inputs, mutate=True)
    with qv.binding(model, native, enabled=True) as stats:
        modules[0].forward()
    assert calls == ['gemm', 'gemm'] and stats['hits'] == 0 and stats['missed_tiles'] == 1
