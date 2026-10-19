import io
import json
import threading

import pytest

import inference_adk_31b_request_pipeline_screen as screen


@pytest.mark.parametrize('fault',[None,'tokens','logprob','cache','preemption'])
def test_frozen_gate_six_http_lanes_and_actual_single_request_witness(tmp_path,monkeypatch,fault):
    data = tmp_path/'data.json'
    data.write_text(json.dumps(dict(sessions=[dict(turns=[dict(prompt_token_ids=[i,t]) for t in range(3)]) for i in range(6)])))
    monkeypatch.setattr(screen.b1,'actual_workers',lambda _:[])
    monkeypatch.setattr(screen,'urlopen',lambda *a,**kw:io.BytesIO(
        ('vllm:num_preemptions_total{engine="0"} '+str(int(fault=='preemption'))+'\n').encode()))
    barrier = threading.Barrier(6)
    lock = threading.Lock()
    state = dict(active=0,peak=0,calls=0)
    def post(port,route,payload):
        mode = json.loads((tmp_path/'request_pipeline_mode.json').read_text())
        parallel = threading.current_thread() is not threading.main_thread()
        with lock:
            state['active']+=1
            state['peak']=max(state['peak'],state['active'])
            state['calls']+=1
        if parallel:
            barrier.wait(timeout=5)
        choice = dict(index=0,token_ids=[2 if parallel and fault=='tokens' else 1]*128,text='same',finish_reason='length',
            logprobs=dict(top_logprobs=[{str(i):float(i) for i in range(5)} for _ in range(128)]))
        if parallel and fault=='logprob':
            choice['logprobs']['top_logprobs'][0]['0']=.0006
        with lock:
            with (tmp_path/'request_pipeline_steps.jsonl').open('a') as f:
                f.write(json.dumps(dict(phase=mode['phase'],isolated=mode['isolated'],total_tokens=1,
                    scheduled=dict(request=1),pipeline_batches=7))+'\n')
            state['active']-=1
        return dict(choices=[choice],usage=dict(prompt_tokens=2,completion_tokens=128,
            prompt_tokens_details=dict(cached_tokens=int(parallel and fault=='cache'))))
    monkeypatch.setattr(screen,'post',post)
    tick = iter(range(100))
    invoke = lambda:screen.screen([],dict(port=1,model='31b'),tmp_path,None,clock=lambda:next(tick),
        spec=dict(data=str(data),serving_gpu_uuids=[]))
    if fault:
        with pytest.raises(ValueError):invoke()
    else:
        result=invoke()
        assert result['paired_frozen_screen_passed'] and state['calls']==57 and state['peak']==6
        assert not result['full_candidate_quality_qualified'] and not result['sustained_50pct_qualified']
    path=tmp_path/'request_pipeline_screen/responses.jsonl'
    assert len(path.read_text().splitlines())==state['calls']
