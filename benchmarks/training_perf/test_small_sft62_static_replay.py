"""Static replay eligibility never excludes an incoming nonzero gradient unnoticed."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import small_sft62_static_replay_cache as candidate
import small_sft62_static_replay_model as model
import small_sft62_static_replay_bracket as bracket
from test_small_sft_compressed_mlp_scratch import Arena,Gate

HERE = Path(__file__).parent


@pytest.mark.parametrize('active',[False,True])
def test_replay_matches_dynamic_selection_and_never_calls_nonzero(monkeypatch,active):
    examples = [dict(input_ids=list(range(9)),loss_start=7) for _ in range(6)]
    policy = candidate.Support(examples,0)
    torch.manual_seed(977)
    x = torch.randn(1,9,16,dtype=torch.bfloat16)
    g = torch.zeros_like(x)
    if active:g[:,6] = 1
    weights = (torch.randn(32,16,dtype=x.dtype),torch.randn(32,16,dtype=x.dtype),torch.randn(16,32,dtype=x.dtype))
    fast = SimpleNamespace(product=lambda t,a,w:t.nn.functional.linear(a,w),gate=SimpleNamespace(_kernel=Gate()))
    fast.input_vjp = lambda *args:(_ for _ in ()).throw(AssertionError('Unexpected whole-dense replay'))
    expected = []
    with torch.no_grad():
        for a,b in zip(x.split(4,1),g.split(4,1)):
            expected.append(candidate.scratch.input_vjp(torch,fast,a,b,weights,arena=Arena(),capacity=4))
    monkeypatch.setattr(torch.Tensor,'nonzero',lambda *a,**k:(_ for _ in ()).throw(AssertionError('Hot host sync')))
    operation = candidate.fixed_scratch(policy);policy.begin(15,9,4)
    values = []
    with torch.no_grad():
        for a,b in zip(x.split(4,1),g.split(4,1)):
            values.append(operation(torch,fast,a,b,weights,arena=Arena(),capacity=4))
    policy.end();proof = policy.verify()
    assert torch.equal(torch.cat(values,1),torch.cat(expected,1))
    assert proof['calls']==3 and proof['checked_outside_support_coordinates']==7*16


def test_wrong_mask_and_missing_chunk_reject_before_qualification():
    examples = [dict(input_ids=list(range(9)),loss_start=7) for _ in range(6)]
    policy = candidate.Support(examples,0);policy.begin(34,9,9)
    g = torch.zeros(1,9,16,dtype=torch.bfloat16);g[:,0] = 1
    policy.fixed_indices(torch,g,g);policy.end()
    with pytest.raises(ValueError,match='outside actual loss-mask'):policy.verify()
    policy = candidate.Support(examples,0);policy.begin(15,9,4)
    with pytest.raises(ValueError,match='chunks must be consumed'):policy.end()
    with pytest.raises(ValueError,match='KV-shared'):candidate.Support(examples,0).begin(14,9,4)


def test_actual_document_and_remote_tail_offsets_do_not_reweight_objective():
    tokens = [32140,32101,32212,32142,32078,32157]
    targets = [436,1396,47,44,40,64]
    examples = [dict(input_ids=range(n),loss_start=n-t) for n,t in zip(tokens,targets)]
    for rank in range(6):
        policy = candidate.Support(examples,rank)
        if rank in (2,3,4):
            policy.begin(15,tokens[rank]-12288,8192)
            assert sum(b-a for _,a,b in policy.pending)==0
        else:
            policy.begin(15,tokens[rank],16384)
            assert sum(b-a for _,a,b in policy.pending)==targets[rank]
            policy.pending = None
            policy.begin(15,12288,16384)
            peer = candidate.PARTNERS[rank]
            assert sum(b-a for _,a,b in policy.pending)==targets[peer]
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    changed = model.rewrite(source)
    assert changed.replace("'../small_sft62_static_replay_cache.py'","'../small_sft_compressed_mlp_scratch_cache.py'",1)==model.parent.rewrite(source)
    compile(model.source(),'static_replay_model','exec');compile(bracket.source(),'static_replay_bracket','exec')
