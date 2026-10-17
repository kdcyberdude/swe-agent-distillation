import io
import json

import pytest

import inference_adk_qwen_native_repro as diagnostic


def test_first_token_variance_cannot_be_reported_as_qualified(tmp_path,monkeypatch):
    data=tmp_path/'data.json';data.write_text(json.dumps(dict(sessions=[dict(turns=[dict(prompt_token_ids=[i])]) for i in range(6)])))
    counters={name:0 for name in ('spec_decode_num_draft_tokens','spec_decode_num_accepted_tokens','num_preemptions')}
    def metrics(*args,**kwargs):
        lines=[f'vllm:{k}_total{{model_name="qwen"}} {v}' for k,v in counters.items()]
        lines += [f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="{i}"}} 1' for i in range(4)]
        return io.BytesIO(('\n'.join(lines)+'\n').encode())
    seen=[]
    def post(port,path,payload=None):
        if payload is None:return
        seen.append(payload)
        counters['spec_decode_num_draft_tokens']=40;counters['spec_decode_num_accepted_tokens']=20
        tokens=payload['max_tokens'];value=-.1 if len(seen)<8 else -.2
        return dict(choices=[dict(token_ids=[9]*tokens,logprobs=dict(top_logprobs=[{'token_id:9':value}]*tokens))],
            usage=dict(completion_tokens=tokens,prompt_tokens=1,prompt_tokens_details=dict(cached_tokens=0)))
    monkeypatch.setattr(diagnostic,'urlopen',metrics);monkeypatch.setattr(diagnostic,'post',post)
    result=diagnostic.screen([],dict(model='qwen',port=1),tmp_path,None,clock=lambda:0.,spec=dict(data=str(data)))
    assert result['within_engine_frozen_first_token_repeat_passed'] is False
    assert result['promoted'] is False and result['valid_10minute_workload'] is False
    assert [p['max_tokens'] for p in seen]==[128]+[1]*18
    assert result['warmup_mtp']['positions']==[0,1,2,3]


def test_failed_first_call_retains_exact_input(tmp_path,monkeypatch):
    data=tmp_path/'data.json';data.write_text(json.dumps(dict(sessions=[dict(turns=[dict(prompt_token_ids=[7])])])) )
    monkeypatch.setattr(diagnostic,'urlopen',lambda *a,**kw:io.BytesIO(b''))
    def failed(*a,**kw):raise RuntimeError('HTTP failed')
    monkeypatch.setattr(diagnostic,'post',failed)
    with pytest.raises(RuntimeError,match='HTTP failed'):
        diagnostic.screen([],dict(model='qwen',port=1),tmp_path,None,clock=lambda:0.,spec=dict(data=str(data)))
    row=json.loads((tmp_path/'native_repro/requests.jsonl').read_text())
    assert row['payload']['prompt']==[7] and row['payload']['max_tokens']==128
