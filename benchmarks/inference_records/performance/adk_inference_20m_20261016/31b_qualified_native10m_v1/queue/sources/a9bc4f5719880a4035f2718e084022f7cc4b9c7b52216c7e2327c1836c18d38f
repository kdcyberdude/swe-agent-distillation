import io
import json

import pytest

import inference_adk_31b_b1_functional as policy


def reply(prompt,text='#### 1',tokens=None,history=False):
    tokens=tokens or ([111]*128 if history else [111])
    choice=dict(index=0,text=text,token_ids=tokens,finish_reason='length' if history else 'stop')
    if history:choice['logprobs']=dict(top_logprobs=[{str(i):float(i) for i in range(5)} for _ in range(128)])
    return dict(choices=[choice],usage=dict(prompt_tokens=len(prompt),completion_tokens=len(tokens),
        prompt_tokens_details=dict(cached_tokens=0)))


@pytest.mark.parametrize('changed',[False,True])
def test_history_screen_keeps_warmup_and_rejects_changed_logprobs(tmp_path,monkeypatch,changed):
    data=dict(sessions=[dict(turns=[dict(prompt_token_ids=[i,t]) for t in range(3)]) for i in range(6)])
    source=tmp_path/'data.json';source.write_text(json.dumps(data));seen=[]
    def post(port,path,payload):
        seen.append(payload);out=reply(payload['prompt'],history=True)
        if changed and len(seen)==20:out['choices'][0]['logprobs']['top_logprobs'][0]['0']=.0006
        return out
    monkeypatch.setattr(policy,'post',post)
    assert policy.histories(dict(model='31b',port=1),tmp_path,dict(data=str(source))) is (not changed)
    requests=[json.loads(l) for l in (tmp_path/'history_screen/requests.jsonl').open()]
    assert len(requests)==37 and requests[0]['phase']=='warmup'
    assert all(p['max_tokens']==p['min_tokens']==128 and p['seed']==42 and p['ignore_eos'] for p in seen)


def test_complete_corpus_requires_both_short_gates_and_no_loss():
    expected={('gsm8k',0)};records={('gsm8k',0):dict(native_passed=True,passed=True)}
    assert policy.qualified(expected,records,True,True)['full_quality_qualified']
    assert not policy.qualified(expected,records,False,True)['full_quality_qualified']
    assert not policy.qualified(expected,records,True,False)['full_quality_qualified']
    assert not policy.qualified(expected,{},True,True)['full_quality_qualified']
    records['gsm8k',0]['passed']=False
    assert not policy.qualified(expected,records,True,True)['full_quality_qualified']


def context():
    data=dict(gsm8k=[dict(answer='#### 1') for _ in range(3)],humaneval=[{} for _ in range(2)],retrieval=[dict(answer='#### 1') for _ in range(2)])
    inputs=[dict(dataset=k,index=i,prompt_token_ids=[d,i]) for d,(k,items) in enumerate(data.items()) for i in range(len(items))]
    stock={(r['dataset'],r['index']):dict(token_ids=[111],text='#### 1') for r in inputs}
    return data,inputs,stock,{k:True for k in stock}


@pytest.mark.parametrize('failure',[None,'history','canary','full'])
def test_b1_coverage_reuses_fixed_canary_and_stops_on_first_loss(tmp_path,monkeypatch,failure):
    monkeypatch.setattr(policy,'actual_workers',lambda uuids:[])
    monkeypatch.setattr(policy,'histories',lambda *a:failure!='history')
    monkeypatch.setattr(policy,'urlopen',lambda *a,**k:io.BytesIO(b'vllm:num_preemptions_total{engine="0"} 0\n'))
    monkeypatch.setattr(policy.original,'CANARIES',[('gsm8k',[1])]);seen=[]
    def post(port,path,payload):
        prompt=payload['prompt'];assert isinstance(prompt[0],int);seen.append(payload)
        bad=(failure=='canary' and len(seen)==1) or (failure=='full' and prompt==[0,0])
        return reply(prompt,text='#### 2' if bad else '#### 1',tokens=[222] if bad else [111])
    monkeypatch.setattr(policy,'post',post)
    result=policy.screen([],dict(model='31b',port=1),tmp_path,None,clock=lambda:0.,spec=dict(serving_gpu_uuids=[],docker_image='unused'),context=context())
    assert result['full_quality_qualified'] is (failure is None)
    if failure=='history':assert not seen
    elif failure=='canary':assert len(seen)==1 and result['unique_full_examples']==0
    elif failure=='full':assert len(seen)==3 and result['unique_full_examples']==2
    else:
        assert len(seen)==8 and result['unique_full_examples']==7 and result['reused_canary_full_rows']==1
        canary_calls=[p for p in seen if p['prompt']==[0,1]]
        assert len(canary_calls)==2
        assert {p['max_tokens'] for p in seen}=={512,1024,128}
        rows=[json.loads(l) for l in (tmp_path/'functional/outcomes.jsonl').open()]
        reused=[r for r in rows if r.get('reused_from')]
        assert len(reused)==1 and reused[0]['source_call']==2


def test_actual_worker_mapping_rejects_wrong_rank_and_missing_peer(monkeypatch):
    from gpu_queue import UUIDS
    lines=[f'{uuid}, {100+i}, VLLM::Worker_PP{i}' for i,uuid in enumerate(UUIDS)]
    monkeypatch.setattr(policy.subprocess,'check_output',lambda *a,**k:'\n'.join(lines))
    assert len(policy.actual_workers(UUIDS))==6
    lines.pop()
    with pytest.raises(ValueError,match='all six'):policy.actual_workers(UUIDS)
    lines.append(f'{UUIDS[5]}, 105, VLLM::Worker_PP4')
    with pytest.raises(ValueError,match='mapping'):policy.actual_workers(UUIDS)
