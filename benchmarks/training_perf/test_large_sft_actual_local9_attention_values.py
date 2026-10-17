import pytest
import torch

from benchmarks.training_perf import large_sft_actual_local9_attention_values as candidate


def test_replayed_attention_value_preserves_original_backward_and_token_range(monkeypatch,tmp_path):
    class Layer:
        mode='control'
        def interface(self,module,q,k,v,*args,**kwargs):return q.transpose(1,2)*self.factor,None
    monkeypatch.setattr(candidate.native.actual.production,'LocalLayer',Layer)
    layer=Layer();layer.factor=1
    q=torch.arange(2*1027*4,dtype=torch.bfloat16).reshape(1,2,1027,4);kv=q[:,:1]
    capture=candidate.Values(torch,tmp_path)
    with candidate.binding(capture):expected=layer.interface(None,q,kv,kv)[0]
    capture.publish(True);reference=dict(path=str(tmp_path/'attention_value_cache.json'),sha256=candidate.base.sha(tmp_path/'attention_value_cache.json'))
    replay_path=tmp_path/'replay';replay_path.mkdir();replay=candidate.Values(torch,replay_path,reference)
    layer.factor=3;layer.mode='replay';layer.start=1024;original=Layer.interface
    x=q[:,:,1024:].clone().requires_grad_();k=kv[:,:,1024:]
    with candidate.binding(replay):
        result=layer.interface(None,x,k,k)[0];gradient,=torch.autograd.grad(result,x,torch.ones_like(result))
    assert torch.equal(result,expected[:,1024:]) and torch.equal(gradient,torch.full_like(x,3))
    assert Layer.interface is original and replay.restored and replay.calls=={'replay':1}


def test_full_attention_input_guard_checks_tokens_beyond_prefix_and_restores_inheritance(monkeypatch,tmp_path):
    class Parent:
        mode='control'
        def interface(self,module,q,k,v,*args,**kwargs):return q.transpose(1,2),None
    class Child(Parent):pass
    monkeypatch.setattr(candidate.native.actual.production,'LocalLayer',Child)
    layer=Child();q=torch.ones((1,2,1027,4),dtype=torch.bfloat16);kv=q[:,:1]
    capture=candidate.Values(torch,tmp_path)
    with candidate.binding(capture):layer.interface(None,q,kv,kv)
    capture.publish(True);reference=dict(path=str(tmp_path/'attention_value_cache.json'),sha256=candidate.base.sha(tmp_path/'attention_value_cache.json'))
    path=tmp_path/'replay';path.mkdir();replay=candidate.Values(torch,path,reference)
    changed=q.clone();changed[0,1,1026,3]=2
    with pytest.raises(AssertionError,match='exact represented'):
        with candidate.binding(replay):layer.interface(None,changed,kv,kv)
    assert 'interface' not in Child.__dict__ and Child.interface is Parent.interface
    assert replay.misses==1 and (path/'attention_input_miss.safetensors').exists()
