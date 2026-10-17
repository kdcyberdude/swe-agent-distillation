import io
import json
import threading

import pytest

import inference_adk_31b_concurrency_screen as screen


@pytest.mark.parametrize('failure',[None,'tokens','logprobs','cache','preempted'])
def test_matched_history_work_threads_strict_outputs_and_partial_retention(tmp_path,monkeypatch,failure):
    data=dict(sessions=[dict(turns=[dict(prompt_token_ids=[i,t]) for t in range(3)]) for i in range(6)])
    path=tmp_path/'histories.json';path.write_text(json.dumps(data));barrier=threading.Barrier(2);lock=threading.Lock();state=dict(active=0,peak=0,calls=0)
    monkeypatch.setattr(screen.b1,'actual_workers',lambda u:[])
    metric=f'vllm:num_preemptions_total{{engine="0"}} {int(failure=="preempted")}\n'.encode()
    monkeypatch.setattr(screen,'urlopen',lambda *a,**kw:io.BytesIO(metric))
    def post(port,route,payload):
        parallel=threading.current_thread() is not threading.main_thread()
        with lock:state['active']+=1;state['peak']=max(state['peak'],state['active']);state['calls']+=1
        if parallel:barrier.wait(timeout=5)
        assert payload['max_tokens']==payload['min_tokens']==128 and payload['seed']==42 and payload['logprobs']==5
        choice=dict(index=0,token_ids=[2 if failure=='tokens' and parallel else 1]*128,text='same',finish_reason='length',
            logprobs=dict(top_logprobs=[{str(i):float(i) for i in range(5)} for _ in range(128)]))
        if failure=='logprobs' and parallel:choice['logprobs']['top_logprobs'][0]['0']=.0006
        reply=dict(choices=[choice],usage=dict(prompt_tokens=2,completion_tokens=128,prompt_tokens_details=dict(cached_tokens=int(failure=='cache' and parallel))))
        with lock:state['active']-=1
        return reply
    monkeypatch.setattr(screen,'post',post);tick=iter(range(100));invoke=lambda:screen.screen([],dict(port=1,model='31B'),tmp_path,None,
        clock=lambda:next(tick),spec=dict(data=str(path),serving_gpu_uuids=[]))
    if failure:
        with pytest.raises(ValueError):invoke()
    else:
        result=invoke();assert result['paired_frozen_screen_passed'] and not result['full_quality_qualified'] and state['peak']==2 and state['calls']==57
    responses=tmp_path/'concurrency_screen/responses.jsonl'
    if responses.exists():assert len(responses.read_text().splitlines())==state['calls']


def test_partial_canary_cannot_admit_history_screen(tmp_path,monkeypatch):
    monkeypatch.setattr(screen.qualified,'contract',lambda spec:None)
    p=tmp_path/'partial.json';p.write_text(json.dumps(dict(completed=True,short_canary_passed=False)))
    with pytest.raises(ValueError,match='independently closed'):screen.contract(dict(concurrency_canary=str(p),concurrency_canary_sha256=screen.sha(p)))
