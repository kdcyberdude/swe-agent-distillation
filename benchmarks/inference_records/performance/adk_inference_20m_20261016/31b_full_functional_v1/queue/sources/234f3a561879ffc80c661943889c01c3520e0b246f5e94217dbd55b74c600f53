import io
import json

import pytest

import inference_adk_31b_functional as quality


def test_variable_natural_limits_and_complete_batch_work():
    prompts=[[1],[2]];reply=dict(choices=[dict(index=i,token_ids=[3]*1024,finish_reason='length') for i in range(2)],
        usage=dict(prompt_tokens=2,completion_tokens=2048,prompt_tokens_details=dict(cached_tokens=0)))
    assert len(quality.choices(reply,prompts,1024))==2
    with pytest.raises(ValueError):quality.choices(reply,prompts,512)
    reply['choices'][1]['index']=0
    with pytest.raises(ValueError):quality.choices(reply,prompts,1024)


def test_full_coverage_and_no_new_loss_both_required():
    expected={('gsm8k',0),('retrieval',0)};rows={('gsm8k',0):dict(native_passed=True,passed=True)}
    assert not quality.complete_result(expected,rows)['full_quality_qualified']
    rows['retrieval',0]=dict(native_passed=True,passed=False)
    assert not quality.complete_result(expected,rows)['full_quality_qualified']
    rows['retrieval',0]['passed']=True
    assert quality.complete_result(expected,rows)['full_quality_qualified']


@pytest.mark.parametrize('bad_index',[None,2,7])
def test_screen_canary_reuse_and_early_rejection(tmp_path,monkeypatch,bad_index):
    data={};inputs=[];stock={};scores={}
    for kind,count,base in [('gsm8k',12,10),('humaneval',6,100),('retrieval',2,1000)]:
        data[kind]=[dict(answer='#### 7') for _ in range(count)]
        for i in range(count):
            inputs.append(dict(dataset=kind,index=i,prompt_token_ids=[base+i]))
            text='def identity(x): return x' if kind=='humaneval' else '#### 7'
            stock[kind,i]=dict(token_ids=[base+i+5000],text=text);scores[kind,i]=True
    monkeypatch.setattr(quality,'CANARIES',[('gsm8k',list(range(6))),('humaneval',list(range(6)))])
    monkeypatch.setattr(quality,'urlopen',lambda *a,**kw:io.BytesIO(b'vllm:num_preemptions_total{model_name="31B"} 0\n'))
    seen=[]
    def post(port,path,payload):
        assert payload['temperature']==0 and payload['seed']==42 and not payload['add_special_tokens']
        assert set(payload)<={'model','prompt','add_special_tokens','temperature','seed','max_tokens','return_token_ids'}
        prompts=payload['prompt'] if isinstance(payload['prompt'][0],list) else [payload['prompt']];seen.append(prompts);rows=[]
        for n,p in enumerate(prompts):
            kind='gsm8k' if p[0]<100 else 'humaneval' if p[0]<1000 else 'retrieval';i=p[0]-dict(gsm8k=10,humaneval=100,retrieval=1000)[kind]
            assert payload['max_tokens']==quality.CAPS[kind]
            row=dict(stock[kind,i]);row.update(index=n,finish_reason='stop')
            if kind=='gsm8k' and i==bad_index:row.update(token_ids=[99999],text='#### 999')
            rows.append(row)
        return dict(choices=rows,usage=dict(prompt_tokens=sum(map(len,prompts)),completion_tokens=sum(len(r['token_ids']) for r in rows),prompt_tokens_details=dict(cached_tokens=0)))
    monkeypatch.setattr(quality,'post',post)
    result=quality.screen(None,dict(port=1,model='31B'),tmp_path,None,clock=lambda:1.,
        spec=dict(docker_image='unused'),context=(data,inputs,stock,scores))
    outcomes=[json.loads(l) for l in (tmp_path/'functional/outcomes.jsonl').open()]
    if bad_index is None:
        assert result['full_quality_qualified'] and result['unique_full_examples']==20 and result['HTTP_calls']==7
        full=[r for r in outcomes if r['phase']=='full'];assert len(full)==20 and len({(r['dataset'],r['index']) for r in full})==20
        assert len([r for r in full if r.get('reused_from')=='canary1'])==12
        assert len([p for group in seen for p in group])==32  # 24 canary + 8 remaining; no new calls for reused12.
    elif bad_index==2:
        assert not result['canary_passed'] and not result['full_quality_qualified'] and result['HTTP_calls']==2
        assert result['canary_native_correct_candidate_incorrect']==[dict(dataset='gsm8k',index=2)]
        assert not any(r['phase']=='full' for r in outcomes)
    else:
        assert result['canary_passed'] and not result['full_quality_qualified'] and result['HTTP_calls']==5
        assert result['native_correct_candidate_incorrect']==[dict(dataset='gsm8k',index=7)]
        assert not any(r['dataset']=='retrieval' for r in outcomes)
