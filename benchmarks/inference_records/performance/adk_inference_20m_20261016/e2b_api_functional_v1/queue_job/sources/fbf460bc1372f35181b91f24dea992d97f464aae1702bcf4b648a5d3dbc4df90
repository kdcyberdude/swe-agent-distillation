import json

import pytest

import inference_adk_e2b_functional as functional


def test_partial_or_duplicate_coverage_cannot_qualify():
    expected={('gsm8k',0),('gsm8k',1)}
    row=dict(dataset='gsm8k',index=0)
    for records in ([row],[row,row]):
        result=functional.complete_result(expected,records,[])
        assert not result['full_corpus_complete'] and not result['paired_no_regression_on_full_corpus']
    complete=[row,dict(dataset='gsm8k',index=1)]
    assert functional.complete_result(expected,complete,[])['paired_no_regression_on_full_corpus']
    assert not functional.complete_result(expected,complete,[dict(dataset='gsm8k',index=1)])['paired_no_regression_on_full_corpus']


def test_first_functional_loss_stops_expensive_remainder_and_preserves_calls(tmp_path,monkeypatch):
    data={'gsm8k':[dict(answer='#### 1') for _ in range(18)]}
    inputs=[dict(dataset='gsm8k',index=i,prompt_token_ids=[i]) for i in range(18)]
    reference={('gsm8k',i):dict(token_ids=[1],text='#### 1') for i in range(18)}
    scores={k:True for k in reference}
    monkeypatch.setattr(functional,'contract',lambda spec:(data,inputs,reference,scores))
    import io
    monkeypatch.setattr(functional,'urlopen',lambda *a,**kw:io.BytesIO(b'vllm:num_preemptions_total{model="e2b"} 0\n'))
    seen=[]
    def post(port,path,payload,rank):
        seen.append((payload,rank))
        return dict(choices=[dict(text='#### 2',token_ids=[2])],usage=dict(prompt_tokens=1,
            completion_tokens=1,prompt_tokens_details=dict(cached_tokens=0)))
    monkeypatch.setattr(functional,'post',post)
    result=functional.screen([],dict(model='e2b',port=1),tmp_path,None,clock=lambda:0.,
        spec=dict(shards=17,serving_gpu_uuids=functional.native.UUIDS,reference_generation='unused',reference_sha256={}))
    assert len(seen)==2 and len(result['native_correct_candidate_incorrect'])==2
    assert not result['full_corpus_complete'] and not result['paired_no_regression_on_full_corpus']
    requests=[json.loads(line) for line in (tmp_path/'functional/requests.jsonl').read_text().splitlines()]
    assert [r['payload']['prompt'] for r in requests]==[[0],[17]]
    assert [r['rank'] for r in requests]==[0,5]


def test_rejects_reduced_corpus_before_model_admission(monkeypatch):
    monkeypatch.setattr(functional,'datasets',lambda spec:dict(gsm8k=[{}],humaneval=[],retrieval=[]))
    with pytest.raises(ValueError,match='full unchanged1501'):
        functional.contract({})
