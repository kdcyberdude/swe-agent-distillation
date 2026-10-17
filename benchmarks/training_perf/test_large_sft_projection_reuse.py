"""Exercise retained sibling lifetime guards without model or CUDA access."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


HERE = Path(__file__).parent


def load_helper():
    path = HERE / 'research/sft31-current-grouped-training-binding-resume-20261009-reuse-helper-v1.py'
    spec = importlib.util.spec_from_file_location('test_native_sibling_reuse', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Input:
    def __init__(self):
        self.value = torch.zeros(1, 17, 5376, dtype=torch.bfloat16)
        self.device = SimpleNamespace(type='cuda', index=0)
        self.dtype = self.value.dtype
        self.shape = self.value.shape
    def __getattr__(self, name):
        return getattr(self.value, name)


@pytest.fixture
def native_fixture(monkeypatch):
    calls = []
    value = torch.arange(43008, dtype=torch.float32).to(torch.bfloat16).reshape(1, 1, -1).repeat(1, 17, 1)
    def gemm(*args, **kwargs):
        calls.append('gemm')
        return value.clone()
    marlin = SimpleNamespace(should_use_atomic_add_reduce=lambda *a: False,
        marlin_make_empty=lambda *a: None, marlin_make_workspace_new=lambda *a: None,
        apply_gptq_marlin_linear=gemm)
    monkeypatch.setitem(sys.modules, 'vllm.model_executor.layers.quantization.utils',
                        SimpleNamespace(marlin_utils=marlin))
    monkeypatch.setitem(sys.modules, 'vllm.scalar_type', SimpleNamespace(scalar_types=SimpleNamespace(uint4b8=0)))
    path = HERE.parents[1] / 'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'
    native = SimpleNamespace(__file__=str(path), require=lambda ok, msg: None if ok else (_ for _ in ()).throw(ValueError(msg)),
        torch=torch, _METRICS={'native_forward_calls': 0},
        _native_prepared=lambda *a: (None, None), checkpoint_stat=lambda *a: (1, 2, 3, 4))
    helper = load_helper()
    namespace = dict(vars(native))
    exec(compile(helper.function_source(path.read_text()), '<original-native-forward>', 'exec'), namespace)
    native._native_forward = namespace['_native_forward']
    spec = dict(path='model', group_stems=('gate', 'up'), group_shape=(43008, 5376),
        shape=(21504, 5376), checkpoint_stat=(1, 2, 3, 4), output_slice=(0, 21504))
    return helper, native, spec, value, calls


def test_two_sibling_calls_use_one_gemm_and_restore_on_close(native_fixture):
    helper, native, spec, expected, calls = native_fixture
    original = native._native_forward
    inputs = Input()
    with helper.sibling_output_reuse(native, True) as (stats, begin, end):
        begin(dict(path='model', stems=['gate', 'up']), inputs)
        gate = native._native_forward(inputs, spec)
        up = native._native_forward(inputs, {**spec, 'output_slice': (21504, 43008)})
        end()
    torch.testing.assert_close(gate, expected[..., :21504], rtol=0, atol=0)
    torch.testing.assert_close(up, expected[..., 21504:], rtol=0, atol=0)
    assert calls == ['gemm'] and stats['sibling_hits'] == 1
    assert native._native_forward is original and stats['retained_cache_empty_after_close']


def test_input_mutation_cannot_reuse_stale_sibling(native_fixture):
    helper, native, spec, _, calls = native_fixture
    inputs = Input()
    with helper.sibling_output_reuse(native, True) as (stats, begin, end):
        begin(dict(path='model', stems=['gate', 'up']), inputs)
        native._native_forward(inputs, spec)
        inputs.value.add_(1)
        native._native_forward(inputs, {**spec, 'output_slice': (21504, 43008)})
        end()
    assert calls == ['gemm', 'gemm'] and stats['input_guard_misses'] == 1


def test_interrupted_checkpoint_releases_sibling_and_restores_method(native_fixture):
    helper, native, spec, _, _ = native_fixture
    original = native._native_forward
    inputs = Input()
    with pytest.raises(RuntimeError, match='early stop'):
        with helper.sibling_output_reuse(native, True) as (stats, begin, end):
            begin(dict(path='model', stems=['gate', 'up']), inputs)
            native._native_forward(inputs, spec)
            end(interrupted=True)
            raise RuntimeError('early stop')
    assert native._native_forward is original and stats['retained_cache_empty_after_close']
