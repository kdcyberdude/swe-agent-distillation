from pathlib import Path

import pytest
import torch

import small_sft62_warm_replay_cache as candidate
import small_sft62_warm_replay_model as model
import small_sft62_warm_replay_bracket as bracket


def test_complete_warmup_checks_support_then_reuses_same_indices(monkeypatch):
    examples = [dict(input_ids=list(range(9)),loss_start=7) for _ in range(6)]
    policy = candidate.Support(examples,0)
    g = torch.zeros(1,9,16,dtype=torch.bfloat16);g[:,6:8] = 1
    def update():
        for layer in range(34,14,-1):
            policy.begin(layer,9,4)
            indices = []
            for incoming in g.split(4,1):
                indices.append(policy.fixed_indices(torch,incoming,incoming).tolist())
            assert indices==[[],[2,3],[]]
            policy.end()
    update();checked = policy.checked_coordinates
    monkeypatch.setattr(torch.Tensor,'ne',lambda *a,**k:(_ for _ in ()).throw(AssertionError('Repeated support scan')))
    update();proof = policy.verify()
    assert proof['calls']==120 and proof['warmup_guarded_calls']==60
    assert proof['checked_outside_support_coordinates']==checked==20*7*16
    assert proof['warmup_layers']==list(range(15,35))


def test_bad_warmup_and_incomplete_warmup_rejected():
    examples = [dict(input_ids=list(range(9)),loss_start=7) for _ in range(6)]
    policy = candidate.Support(examples,0);policy.begin(34,9,4)
    g = torch.ones(1,9,16,dtype=torch.bfloat16)
    for incoming in g.split(4,1):policy.fixed_indices(torch,incoming,incoming)
    policy.end()
    with pytest.raises(ValueError,match='outside actual loss-mask'):policy.verify()
    policy = candidate.Support(examples,0);policy.begin(34,9,4);g.zero_()
    for incoming in g.split(4,1):policy.fixed_indices(torch,incoming,incoming)
    policy.end()
    with pytest.raises(ValueError,match='complete60call'):policy.verify()


def test_shared_kv_keeps_late_hidden_adjoint_positionwise_without_pruning_root_gradient():
    torch.manual_seed(991)
    root = torch.randn(9,8,dtype=torch.float64,requires_grad=True)
    hidden = torch.randn(9,8,dtype=torch.float64,requires_grad=True)
    key,value = root @ torch.randn(8,8,dtype=torch.float64),root @ torch.randn(8,8,dtype=torch.float64)
    x = hidden
    mask = torch.arange(9)[:,None]<torch.arange(9)[None,:]
    for _ in range(3):
        query = x @ torch.randn(8,8,dtype=torch.float64)
        p = (query @ key.T).masked_fill(mask,-torch.inf).softmax(-1)
        x = x+p@value
        x = x+torch.tanh(x@torch.randn(8,8,dtype=torch.float64))
    late,early = torch.autograd.grad(x[6:8].square().sum(),(hidden,root))
    assert torch.count_nonzero(late[:6])==0 and torch.count_nonzero(late[8:])==0
    assert torch.count_nonzero(late[6:8])>0 and torch.count_nonzero(early[:6])>0


def test_worker_composition_changes_only_replay_support_policy():
    source = Path(model.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    assert model.rewrite(source).replace("'../small_sft62_warm_replay_cache.py'",
        "'../small_sft_compressed_mlp_scratch_cache.py'",1)==model.parent.rewrite(source)
    compile(model.source(),'warm_replay_model','exec');compile(bracket.source(),'warm_replay_bracket','exec')
