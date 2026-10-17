from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_token_pipeline_run as candidate


@pytest.mark.parametrize('stage',[0,1,5])
def test_loader_keeps_native_seed_BF16_trainability_and_tied_embedding(monkeypatch,stage):
    import safetensors
    policy=torch.nn.Module();policy.text_model=torch.nn.Module()
    policy.text_model.embed_tokens=torch.nn.Embedding(3,2,device='meta',dtype=torch.bfloat16)
    policy.lm_head=torch.nn.Linear(2,3,bias=False,device='meta',dtype=torch.bfloat16)
    policy.lm_head.weight=policy.text_model.embed_tokens.weight
    policy.text_model.norm=torch.nn.LayerNorm(2,bias=False,device='meta',dtype=torch.bfloat16)
    policy.text_model.norm.weight.requires_grad_(False)
    policy.text_model.layers=torch.nn.ModuleList([torch.nn.Module()])
    block=policy.text_model.layers[0]
    for name in ('q','v'):
        module=torch.nn.Module();setattr(block,name,module)
        module.lora_A=torch.nn.Linear(2,2,bias=False,device='meta',dtype=torch.bfloat16)
        module.lora_B=torch.nn.Linear(2,2,bias=False,device='meta',dtype=torch.bfloat16)
    block.layer_scalar=torch.nn.Parameter(torch.empty((),device='meta',dtype=torch.bfloat16),requires_grad=False)
    source=dict(norm=torch.tensor([1.,2.]),**{'model.language_model.embed_tokens.weight':torch.arange(6).reshape(3,2)})
    reader=SimpleNamespace(keys=lambda:source.keys(),get_tensor=lambda key:source[key])
    monkeypatch.setattr(safetensors,'safe_open',lambda *_args,**_kwargs:nullcontext(reader))
    original_to=torch.Tensor.to
    def to(tensor,*args,**kwargs):
        if isinstance(kwargs.get('device'),int):kwargs['device']='cpu'
        return original_to(tensor,*args,**kwargs)
    monkeypatch.setattr(torch.Tensor,'to',to)
    old=SimpleNamespace(resum=SimpleNamespace(
        checkpoint_key=lambda name:'norm' if name=='text_model.norm.weight' else None,
        materialize_nonpersistent_buffers=lambda *_args:None))
    candidate.materialize(torch,policy,SimpleNamespace(BASE=candidate.base.ROOT),old,0,stage)
    generator=torch.Generator(device='cpu').manual_seed(7)
    for name in ('q','v'):
        module=getattr(block,name);expected=torch.empty((2,2))
        torch.nn.init.kaiming_uniform_(expected,a=5**.5,generator=generator)
        assert torch.equal(module.lora_A.weight,expected.bfloat16())
        assert module.lora_A.weight.requires_grad and module.lora_B.weight.requires_grad
        assert not module.lora_B.weight.count_nonzero()
    assert block.layer_scalar.item()==1 and not block.layer_scalar.requires_grad
    assert torch.equal(policy.text_model.norm.weight,source['norm'].bfloat16())
    assert not policy.text_model.norm.weight.requires_grad
    assert policy.lm_head.weight is policy.text_model.embed_tokens.weight
    assert policy.lm_head.weight.is_meta==(stage==1)
    if stage!=1:assert not policy.lm_head.weight.requires_grad


@pytest.mark.parametrize('incomplete',[False,True])
def test_global_pipeline_allows_unused_control_store_but_requires_consumed_real_statistics(incomplete):
    layer=object.__new__(candidate.layers.GlobalLayer)
    state=candidate.layers.stage.fast.global_layer.current.ownership.State
    control=state(None,SimpleNamespace(window=None),32212,(0,1,2,3),32140)
    stream=state(None,SimpleNamespace(window=None),32212,(0,1,2,3),32140)
    stream.stored=316;stream.consumed=315 if incomplete else 316
    layer.statistics=control,stream
    layer.values=SimpleNamespace(finish=lambda:None,report=lambda:{'closed':True})
    layer.frame=SimpleNamespace(context=None,ring=SimpleNamespace(cursor=SimpleNamespace(finish=lambda:None,calls=32)))
    layer.replay_calls=layer.skipped_attention_replays=32
    layer.native_checks=dict(O=0,gate=0,up=0,down=0)
    layer.projection_reuses=dict(O=32,gate=32,up=32,down=32)
    if incomplete:
        with pytest.raises(AssertionError):layer.finish()
    else:
        report=layer.finish()
        assert [row['stored'] for row in report['global_statistics']]==[0,316]
