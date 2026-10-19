from types import MethodType, SimpleNamespace

import torch

from benchmarks.training_perf import large_sft_qkv_reuse as qkv
from benchmarks.training_perf.test_large_sft_projection_reuse import Input, native_fixture


def model(native, spec):
    modules = []
    for i in range(60):
        module = SimpleNamespace(layer_idx=i, v_proj=object() if i < 50 else None)
        def forward(self, hidden_states):
            qcount, kcount = (8192, 4096) if self.v_proj is not None else (16384, 2048)
            query = {**spec, 'layer': self.layer_idx, 'stem': 's.q_proj',
                     'group_shape': (qcount+2*kcount, 5376), 'output_slice': (0, qcount)}
            value = {**query, 'stem': 's.v_proj', 'output_slice': (qcount+kcount, qcount+2*kcount)}
            key = {**query, 'stem': 's.k_proj', 'output_slice': (qcount, qcount+kcount)}
            q = native._native_forward(hidden_states, query)
            k = native._native_forward(hidden_states, key)
            v = native._native_forward(hidden_states, value) if self.v_proj is not None else None
            return q, k, v
        module.forward = MethodType(forward, module)
        modules.append(module)
    return SimpleNamespace(text_model=SimpleNamespace(layers=[SimpleNamespace(self_attn=m) for m in modules])), modules


def test_local_and_global_key_outputs_reuse_complete_q_siblings(native_fixture):
    _, native, spec, expected, calls = native_fixture
    native.torch = SimpleNamespace(bfloat16=torch.bfloat16,
        empty=lambda shape, **kwargs: torch.empty(shape, dtype=kwargs['dtype']))
    policy, modules = model(native, spec)
    inputs = Input()
    original = native._native_forward
    with qkv.binding(policy, native, enabled=True) as stats:
        q, k, v = modules[0].forward(inputs)
        torch.testing.assert_close(q, expected[..., :8192], rtol=0, atol=0)
        torch.testing.assert_close(k, expected[..., 8192:12288], rtol=0, atol=0)
        torch.testing.assert_close(v, expected[..., 12288:16384], rtol=0, atol=0)
        q, k, v = modules[59].forward(inputs)
        torch.testing.assert_close(q, expected[..., :16384], rtol=0, atol=0)
        torch.testing.assert_close(k, expected[..., 16384:18432], rtol=0, atol=0)
        assert v is None
    assert calls == ['gemm', 'gemm'] and stats['K_hits'] == 2 and stats['V_hits'] == 1
    assert native._native_forward is original and stats['restored']


def test_root_input_version_change_cannot_return_cached_key(native_fixture):
    _, native, spec, _, calls = native_fixture
    native.torch = SimpleNamespace(bfloat16=torch.bfloat16,
        empty=lambda shape, **kwargs: torch.empty(shape, dtype=kwargs['dtype']))
    policy, modules = model(native, spec)
    inputs = Input()
    old = modules[0].forward
    def mutate(self, hidden_states):
        query = {**spec, 'layer': self.layer_idx, 'stem': 's.q_proj',
                 'group_shape': (16384,5376), 'output_slice': (0,8192)}
        native._native_forward(hidden_states, query)
        hidden_states.value.add_(1)
        return native._native_forward(hidden_states, {**query, 'stem': 's.k_proj', 'output_slice': (8192,12288)})
    modules[0].forward = MethodType(mutate, modules[0])
    with qkv.binding(policy, native, enabled=True) as stats:
        modules[0].forward(inputs)
    assert calls == ['gemm','gemm'] and not stats['K_hits'] and stats['missed_tiles'] == 1
