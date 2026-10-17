import json

import pytest
import torch
from safetensors.torch import load_file

from benchmarks.training_perf import large_sft_actual_local9_attention_boundary as candidate


def test_attention_observer_preserves_result_and_samples_all_heads(monkeypatch,tmp_path):
    class Layer:
        def interface(self,module,q,k,v,*args,**kwargs):return (q+k+v).transpose(1,2),None
    monkeypatch.setattr(candidate.nodes.parent.actual.production,'LocalLayer',Layer)
    value=torch.arange(4*300*2,dtype=torch.bfloat16).reshape(1,4,300,2)
    layer=Layer();layer.positions=(value[:,0],value[:,0]);capture=candidate.Capture(tmp_path)
    original=Layer.interface
    with candidate.binding(capture):result=layer.interface(None,value,value,value)
    assert Layer.interface is original and torch.equal(result[0],(value+value+value).transpose(1,2))
    assert len(capture.records)==6
    saved=load_file(str(tmp_path/'attention_q.safetensors'))['value']
    assert list(saved.shape)==[1,4,256,2] and torch.equal(saved,value[:,:,:256])
    saved_output=load_file(str(tmp_path/'attention_output.safetensors'))['value']
    assert list(saved_output.shape)==[1,256,4,2] and torch.equal(saved_output,result[0][:,:256])


def test_attention_interface_restores_inherited_method_after_failure(monkeypatch,tmp_path):
    class Parent:
        def interface(self,*args,**kwargs):raise RuntimeError('retained failure')
    class Child(Parent):pass
    monkeypatch.setattr(candidate.nodes.parent.actual.production,'LocalLayer',Child)
    child=Child();child.positions=(torch.ones((1,2,2)),torch.ones((1,2,2)))
    capture=candidate.Capture(tmp_path);value=torch.ones((1,1,2,2),dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        with candidate.binding(capture):child.interface(None,value,value,value)
    assert 'interface' not in Child.__dict__ and Child.interface is Parent.interface
    assert json.loads((tmp_path/'actual_attention_boundary.json').read_text())['interface_restored']
