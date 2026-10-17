from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from benchmarks.training_perf import large_sft_native_layer_chain_capture as candidate


def test_actual_forward_and_backward_taps_preserve_tensors_and_stop_after_warmup(tmp_path,monkeypatch):
    monkeypatch.setattr(candidate,'TOKENS',3)
    class Layer(torch.nn.Module):
        def forward(self,hidden):return hidden*2
    layers=[Layer() for _ in range(60)];policy=SimpleNamespace(text_model=SimpleNamespace(layers=layers))
    factory=SimpleNamespace(make_policy=lambda:policy);original_factory=factory.make_policy
    original_forwards=[layer.forward for layer in layers]
    capture=candidate.Capture(torch,tmp_path,2,{'source.py':'tested'})
    value=torch.linspace(-1,1,3*5376,dtype=torch.bfloat16).view(1,3,5376)
    with candidate.factory_binding(factory,capture):
        assert factory.make_policy() is policy
        with torch.no_grad():
            current=value
            for index in candidate.LAYERS:current=layers[index](current)
        hidden=value.clone().requires_grad_();current=hidden
        for index in candidate.LAYERS:current=layers[index](current)
        incoming=torch.ones_like(current);gradient,=torch.autograd.grad(current,hidden,incoming)
        assert torch.equal(current,value*128) and torch.equal(gradient,torch.full_like(value,128))
        capture.close();assert len(capture.records)==21
        root=load_file(str(tmp_path/'rank2.layer0.root.safetensors'))['root']
        actual=load_file(str(tmp_path/'rank2.layer0.input_gradient.safetensors'))['input_gradient']
        assert torch.equal(root.view(torch.int16),value.view(torch.int16)) and torch.equal(actual,gradient)
        # Later genuine updates may reuse modules; they add no captures/hooks.
        layers[0](hidden).sum().backward()
        assert len(capture.records)==21
    assert factory.make_policy is original_factory
    assert all(layer.forward==old for layer,old in zip(layers,original_forwards))


def test_missing_actual_backward_and_factory_failure_are_not_silent(tmp_path,monkeypatch):
    capture=candidate.Capture(torch,tmp_path,2,{'source.py':'tested'})
    with pytest.raises(AssertionError):capture.close()
    def fail():raise RuntimeError('native factory failure')
    factory=SimpleNamespace(make_policy=fail)
    with pytest.raises(RuntimeError,match='native factory failure'):
        with candidate.factory_binding(factory,capture):factory.make_policy()
    assert factory.make_policy is fail


def test_native_frozen_first_root_does_not_require_an_unneeded_input_gradient(tmp_path,monkeypatch):
    monkeypatch.setattr(candidate,'TOKENS',3)
    capture=candidate.Capture(torch,tmp_path,2,{'source.py':'tested'})
    frozen=torch.ones((1,3,5376),dtype=torch.bfloat16)
    parameter=torch.nn.Parameter(torch.zeros((),dtype=torch.bfloat16))
    current=capture.call(0,lambda value:value+parameter,frozen)
    for index in candidate.LAYERS[1:]:current=capture.call(index,lambda value:value*2,current)
    current.sum().backward();capture.close()
    assert len(capture.records)==20 and (0,'input_gradient') not in capture.records
