import copy
import json

import pytest

from inference_adk_qwen_matched import compare,metric_delta
import inference_adk_qwen_matched as matched_screen


def test_requires_actual_mtp_counters_and_zero_preemptions():
    before={f'vllm:{name}_total{{model_name="qwen"}}':0. for name in
        ('spec_decode_num_draft_tokens','spec_decode_num_accepted_tokens','num_preemptions')}
    after=before|{'vllm:spec_decode_num_draft_tokens_total{model_name="qwen"}':40.,
        'vllm:spec_decode_num_accepted_tokens_total{model_name="qwen"}':20.}
    after|={f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="{i}"}}':1. for i in range(4)}
    assert metric_delta(before,after)['positions']==[0,1,2,3]
    with pytest.raises(ValueError,match='zero preemptions'):
        metric_delta(before,after|{'vllm:num_preemptions_total{model_name="qwen"}':1.})
    with pytest.raises(ValueError,match='Missing required'):
        metric_delta({},after)


def test_no_gain_when_native_brackets_or_cache_work_differ():
    choice=dict(token_ids=[1],logprobs=dict(top_logprobs=[{'token_id:1':-.2}]))
    reply=dict(choices=[choice],usage=dict(prompt_tokens_details=dict(cached_tokens=0)))
    before=dict(wall_seconds=10.,responses=[dict(reply=reply)])
    candidate=copy.deepcopy(before);candidate['wall_seconds']=5.
    after=copy.deepcopy(before);after['wall_seconds']=9.
    assert compare(before,candidate,after)['conservative_gain']==1.8
    after['responses'][0]['reply']['choices'][0]['token_ids']=[2]
    assert compare(before,candidate,after)['conservative_gain'] is None
    after=copy.deepcopy(before);candidate['responses'][0]['reply']['usage']['prompt_tokens_details']['cached_tokens']=32
    assert compare(before,candidate,after)['conservative_gain'] is None


def test_failed_warmup_request_is_preserved(tmp_path,monkeypatch):
    data=tmp_path/'data.json';data.write_text(json.dumps(dict(sessions=[dict(turns=[dict(prompt_token_ids=[7])])])) )
    def failed(*a,**kw):raise RuntimeError('request failed')
    monkeypatch.setattr(matched_screen,'post',failed)
    with pytest.raises(RuntimeError,match='request failed'):
        matched_screen.screen([],dict(model='qwen',port=1),tmp_path,None,clock=lambda:0.,spec=dict(data=str(data)))
    rows=[json.loads(s) for s in (tmp_path/'matched_screen/requests.jsonl').read_text().splitlines()]
    assert len(rows)==1 and rows[0]['policy']=='warmup' and rows[0]['payload']['prompt']==[7]
