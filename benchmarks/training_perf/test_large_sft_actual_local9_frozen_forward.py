from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_actual_local9_frozen_forward as candidate


def test_retained_forward_matches_inputs_and_preserves_original_autograd_backward(tmp_path):
    capture_path=tmp_path/'capture';capture_path.mkdir()
    spec=dict(layer=9,stem='layer9.fixed',shape=[4,4])
    weight=torch.arange(16,dtype=torch.bfloat16).reshape(4,4)/16
    value=torch.ones((1,1027,4),dtype=torch.bfloat16)
    native=SimpleNamespace(_native_forward=lambda inputs,spec:inputs@weight.T)
    store=candidate.Store(torch,capture_path)
    with candidate.binding(native,store):expected=native._native_forward(value,spec)
    store.publish(True);reference=dict(path=str(capture_path/'frozen_forward_cache.json'),sha256=candidate.base.sha(capture_path/'frozen_forward_cache.json'))
    replay_path=tmp_path/'replay';replay_path.mkdir();replay=candidate.Store(torch,replay_path,reference)
    class OriginalFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x):return native._native_forward(x,spec)
        @staticmethod
        def backward(ctx,g):return g@weight
    x=value.clone().requires_grad_()
    with candidate.binding(native,replay):
        result=OriginalFunction.apply(x);gradient,=torch.autograd.grad(result,x,torch.ones_like(result))
    assert torch.equal(result,expected) and torch.equal(gradient,torch.ones_like(result)@weight)
    assert replay.misses==0 and replay.hits==2 and len(store.records)==2
    with candidate.binding(native,replay),pytest.raises(AssertionError,match='No exact represented'):
        native._native_forward(value+1,spec)
    assert replay.misses==1 and (replay_path/'frozen_forward_miss.safetensors').exists()


def test_capture_cap_and_native_hook_restore_on_failure(tmp_path):
    native=SimpleNamespace(_native_forward=lambda x,spec:x);original=native._native_forward
    store=candidate.Store(torch,tmp_path,cap=1)
    with pytest.raises(AssertionError,match='retained-byte cap'):
        with candidate.binding(native,store):native._native_forward(torch.ones((1,2,4),dtype=torch.bfloat16),dict(layer=9,stem='fixed',shape=[4,4]))
    assert native._native_forward is original and not store.records
