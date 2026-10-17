from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from benchmarks.training_perf import large_sft_actual_local9_node_capture as candidate


def test_module_capture_preserves_outputs_gradients_and_first_call_prefixes(tmp_path):
    module=torch.nn.Sequential(torch.nn.Linear(4,4,bias=False,dtype=torch.bfloat16),torch.nn.Identity())
    value=torch.arange(1200,dtype=torch.bfloat16).reshape(1,300,4).requires_grad_()
    expected=module(value);gradient,=torch.autograd.grad(expected,value,torch.ones_like(expected))
    capture=candidate.Capture(torch,tmp_path)
    with capture.binding(module):
        result=module(value);actual,=torch.autograd.grad(result,value,torch.ones_like(result))
        module(value+1)
    assert torch.equal(result,expected) and torch.equal(actual,gradient)
    assert len(capture.records)==4 and not capture.handles
    record=capture.records[0];saved=load_file(record['path'])['value']
    assert record['prefix_shape']==[256,4] and torch.equal(saved,value.detach()[0,:256])
    assert all(not child._forward_hooks and not child._forward_pre_hooks for child in module.modules())


def test_factory_and_hooks_restore_after_failure(tmp_path):
    layer=torch.nn.Sequential(torch.nn.Identity());policy=SimpleNamespace(text_model=SimpleNamespace(layers=[layer]*10))
    original=lambda:policy;factory=SimpleNamespace(make_policy=original);capture=candidate.Capture(torch,tmp_path)
    with pytest.raises(RuntimeError,match='retained failure'):
        with candidate.factory_binding(factory,capture):
            factory.make_policy();layer(torch.ones((1,2,4),dtype=torch.bfloat16))
            raise RuntimeError('retained failure')
    assert factory.make_policy is original and not capture.handles and len(capture.records)==2
    assert not layer[0]._forward_hooks and not layer[0]._forward_pre_hooks
