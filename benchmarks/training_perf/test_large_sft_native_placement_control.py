import json
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_native_placement_control as candidate


def test_same_six_documents_masks_and_canonical_ids_are_required(tmp_path):
    targets=[480,680,47,170,210,440]
    examples=[dict(input_ids=[i]*length,loss_start=length-target,canonical_task_number=100+i)
        for i,(length,target) in enumerate(zip(candidate.LENGTHS,targets))]
    fixture=dict(examples=examples,global_target_tokens=2027,objective='same global token mean')
    original=tmp_path/'original.json';original.write_text(json.dumps(fixture))
    current=tmp_path/'placed.json';placed={**fixture,'examples':[examples[i] for i in candidate.DOCUMENTS]};current.write_text(json.dumps(placed))
    plan=dict(native_original_inputs=dict(path=str(original),sha256=candidate.base.sha(original)),
        inputs=str(current),native_document_by_rank=list(candidate.DOCUMENTS),
        operation=dict(actual_tokens=[candidate.LENGTHS[i] for i in candidate.DOCUMENTS]))
    assert candidate.validate_fixture(plan)['examples'][0]['canonical_task_number']==102
    placed['examples'][0]['loss_start']+=1;current.write_text(json.dumps(placed))
    with pytest.raises(AssertionError):candidate.validate_fixture(plan)


def test_original_statistics_state_uses_correct_physical_peer_lengths_and_restores(monkeypatch):
    stats=candidate.statistics;cursor=object();calls=[]
    active=SimpleNamespace(objective=0,rank=0,tokens=candidate.LENGTHS[2],weights=SimpleNamespace(cursor=cursor))
    monkeypatch.setattr(stats.upstream.cache,'ACTIVE',active)
    monkeypatch.setattr(stats,'STATES',{});monkeypatch.setattr(stats,'WARM',[])
    def state(torch,selected,total,heads,peer):
        calls.append((total,heads,peer));return SimpleNamespace(cursor=selected)
    monkeypatch.setattr(stats.ownership,'State',state);original=stats.state
    plan=dict(operation=dict(actual_tokens=[candidate.LENGTHS[i] for i in candidate.DOCUMENTS]))
    with pytest.raises(RuntimeError):
        with candidate.state_binding(plan) as proof:
            stats.state(None);raise RuntimeError('retained failure')
    assert calls==[(32212,(0,1,2,3),32140)]
    assert stats.state is original and proof['restored'] and proof['calls']==1
