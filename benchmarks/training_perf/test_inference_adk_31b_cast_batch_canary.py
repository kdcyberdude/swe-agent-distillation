import io
import json

import pytest

import inference_adk_31b_cast_batch_canary as canary
import inference_adk_metrics_10m as metrics
from test_inference_adk_31b_cast_policy_prefix import rows


@pytest.mark.parametrize('fault',[None,'loss','repeat','cache','nomixed','preemption'])
def test_original_companions_and_sensitive_cases_keep_first_responses_and_cleanup(tmp_path,monkeypatch,fault):
    keys=[(kind,i) for kind,indices in canary.GROUPS for i in indices]
    requests=tmp_path/'original.jsonl'; stock=tmp_path/'stock.jsonl'; scores=tmp_path/'scores.jsonl'
    requests.write_text(''.join(json.dumps(dict(dataset=k,index=i,prompt_token_ids=[i+1,2000]))+'\n' for k,i in keys))
    stock.write_text(''.join(json.dumps(dict(dataset=k,index=i,token_ids=[1],text='####42'))+'\n' for k,i in keys))
    scores.write_text(''.join(json.dumps(dict(dataset=k,index=i,passed=True))+'\n' for k,i in keys))
    monkeypatch.setattr(canary,'datasets',lambda _:dict(gsm8k=[dict(answer='####42')]*834,humaneval=[{}]*132))
    monkeypatch.setattr(canary.partition.original.pipeline.b1,'actual_workers',lambda _:[])
    monkeypatch.setattr(canary.partition,'verify_placement',lambda *a:None)
    monkeypatch.setattr(canary,'wait_for_board_tail',lambda *a:{})
    monkeypatch.setattr(canary,'urlopen',lambda *a,**kw:io.BytesIO(
        ('vllm:num_preemptions_total{engine="0"} '+str(int(fault=='preemption'))+'\n').encode()))
    calls=[]
    def post(port,route,payload):
        if route=='collective_rpc': return dict(results=rows())
        calls.append(payload)
        assert 'min_tokens' not in payload and 'ignore_eos' not in payload
        assert payload['temperature']==0. and payload['seed']==42
        assert payload['max_tokens']==(512 if payload['prompt'][0][0]<127 or payload['prompt'][0][0]>132 else 1024)
        choices=[]
        for index,prompt in enumerate(payload['prompt']):
            lost=fault=='loss' and prompt[0]==832
            choices.append(dict(index=index,token_ids=[9 if lost or fault=='repeat' and len(calls)>3 else 1],
                text='####0' if lost else '####42',finish_reason='stop'))
        mode=json.loads((tmp_path/'request_pipeline_mode.json').read_text())
        with (tmp_path/'request_pipeline_steps.jsonl').open('a') as f:
            f.write(json.dumps(mode|dict(total_tokens=len(choices),pipeline_batches=7,
                scheduled={str(i):1 for i in range(1 if fault=='nomixed' else len(choices))}))+'\n')
        return dict(choices=choices,usage=dict(prompt_tokens=2*len(choices),completion_tokens=len(choices),
            prompt_tokens_details=dict(cached_tokens=int(fault=='cache'))))
    monkeypatch.setattr(canary,'post',post)
    closed=[]
    class Observer:
        def __init__(self,*a,**kw):pass
        def start(self):pass
        def close(self):closed.append(True)
    for name in ('HardwareCollectors','Sampler','ServerSamples'):monkeypatch.setattr(metrics,name,Observer)
    monkeypatch.setattr(metrics,'wait_for_samples',lambda *a:None)
    spec=dict(reference_requests=str(requests),b1_reference=dict(outputs=str(stock),grades=str(scores)),
        serving_gpu_uuids=[],pp_layer_partition=[])
    invoke=lambda:metrics.observe_campaign(lambda *a,**kw:canary.screen(*a,**kw,spec=spec),[],
        dict(port=1,model='31b',minutes=10),tmp_path,None,[])
    if fault in ('cache','nomixed','preemption'):
        with pytest.raises(ValueError):invoke()
    else:
        result=invoke()
        assert result['short_batch_canary_passed']==(fault is None)
        assert not result['full_quality_qualified'] and not result['sustained_50pct_qualified']
        assert result['budget_exhausted'] is False
        assert len(calls)==(1 if fault=='loss' else 4 if fault=='repeat' else 6)
        assert result['completed_responses']==(6 if fault=='loss' else 21 if fault=='repeat' else 30)
    assert len(closed)==3 and 'cleanup_after' in json.loads((tmp_path/'performance/window.json').read_text())
    p=tmp_path/'cast_batch_canary/responses.jsonl'
    assert len(p.read_text().splitlines())==len(calls) if p.exists() else not calls
