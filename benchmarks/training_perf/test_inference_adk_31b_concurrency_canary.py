from collections import Counter
import io
import json
import threading

import pytest

import inference_adk_31b_concurrency_canary as canary


@pytest.mark.parametrize('failure',[None,'loss','repeat','cache'])
def test_two_independent_calls_preserve_caps_stop_early_and_keep_responses(tmp_path,monkeypatch,failure):
    cases=[(kind,i) for kind,indices in canary.original.CANARIES for i in indices]
    inputs=[dict(dataset=k,index=i,prompt_token_ids=[i]) for k,i in cases]
    outputs=[dict(dataset=k,index=i,token_ids=[1],text='#### 1',finish_reason='stop') for k,i in cases]
    grades=[dict(dataset=k,index=i,passed=True) for k,i in cases]
    files={}
    for name,rows in [('requests',inputs),('outputs',outputs),('grades',grades)]:
        p=tmp_path/(name+'.jsonl');p.write_text(''.join(json.dumps(r)+'\n' for r in rows));files[name]=str(p)
    data={k:[dict(answer='#### 1') for _ in range(max(indices)+1)] for k,indices in canary.original.CANARIES}
    monkeypatch.setattr(canary,'datasets',lambda s:data);monkeypatch.setattr(canary.b1,'actual_workers',lambda u:[])
    monkeypatch.setattr(canary,'urlopen',lambda *a,**kw:io.BytesIO(b'vllm:num_preemptions_total{engine="0"} 0\n'))
    barrier=threading.Barrier(2);lock=threading.Lock();state=dict(active=0,peak=0,calls=0);seen=Counter()
    def post(port,route,payload):
        with lock:
            state['active']+=1;state['peak']=max(state['peak'],state['active']);state['calls']+=1
            index=payload['prompt'][0];seen[index]+=1;repeat=seen[index]-1
        barrier.wait(timeout=5)
        assert payload['temperature']==0 and payload['seed']==42 and 'logprobs' not in payload
        assert payload['max_tokens']==(512 if index>=828 else 1024)
        wrong=failure=='loss' and index==828;changed=failure=='repeat' and repeat and index==828
        reply=dict(choices=[dict(index=0,token_ids=[2] if wrong or changed else [1],text='#### 2' if wrong else '#### 1',finish_reason='stop')],
                   usage=dict(prompt_tokens=1,completion_tokens=1,prompt_tokens_details=dict(cached_tokens=int(failure=='cache'))))
        with lock:state['active']-=1
        return reply
    monkeypatch.setattr(canary,'post',post);spec=dict(reference_requests=files['requests'],b1_reference=dict(outputs=files['outputs'],grades=files['grades']),serving_gpu_uuids=[],docker_image='CPU_fixture')
    invoke=lambda:canary.screen([],dict(model='31B',port=1),tmp_path/'run',None,clock=lambda:0.,spec=spec)
    (tmp_path/'run').mkdir()
    if failure=='cache':
        with pytest.raises(ValueError):invoke()
    else:
        result=invoke();assert result['short_gate_passed'] is (failure is None) and not result['full_quality_qualified']
        assert result['completed_responses']==(2 if failure=='loss' else 14 if failure=='repeat' else 24)
    assert state['peak']==2
    assert len((tmp_path/'run/concurrency_canary/responses.jsonl').read_text().splitlines())==state['calls']


@pytest.mark.parametrize('failure',[None,'audit','union'])
def test_qualified_B1_cache_binds_new_correct_union(tmp_path,monkeypatch,failure):
    monkeypatch.setattr(canary.qualified,'contract',lambda s:None)
    out=tmp_path/'outputs';out.write_text('CPU_fixture');grades=tmp_path/'grades';grades.write_text('CPU_fixture')
    manifest=tmp_path/'manifest';record=dict(completed=True,native_full_quality_qualified=True,original_cases=1501,
        qualified_B1_correct_cases=1457 if failure=='union' else 1458,source_sha256={'audit':'bad' if failure=='audit' else 'valid',str(out):canary.sha(out),str(grades):canary.sha(grades)})
    manifest.write_text(json.dumps(record));spec=dict(independent_request_concurrency=2,native_full_quality='audit',native_full_quality_sha256='valid',
        b1_reference=dict(manifest=str(manifest),outputs=str(out),grades=str(grades),sha256={str(p):canary.sha(p) for p in (manifest,out,grades)}))
    if failure:
        with pytest.raises(ValueError,match='including newly correct'):canary.contract(spec)
    else:canary.contract(spec)
