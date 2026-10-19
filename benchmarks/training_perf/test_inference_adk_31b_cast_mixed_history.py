import io
import json
import threading

import pytest

import inference_adk_31b_cast_mixed_history as candidate
import inference_adk_metrics_10m as metrics
from test_inference_adk_31b_cast_policy_prefix import rows


@pytest.mark.parametrize('fault',[None,'tokens','logprob','cache','nomixed'])
def test_native_mixed_history_gates_and_actual_observer_cleanup(tmp_path,monkeypatch,fault):
    data=tmp_path/'data.json';data.write_text(json.dumps(dict(maximum_output_tokens=2048,
        sessions=[dict(turns=[dict(prompt_token_ids=[i,9])]) for i in range(6)])))
    monkeypatch.setattr(candidate.base.pipeline.b1,'actual_workers',lambda _:[])
    monkeypatch.setattr(candidate.base.partition,'verify_placement',lambda *a:None)
    monkeypatch.setattr(candidate.base,'wait_for_board_tail',lambda *a:{})
    monkeypatch.setattr(candidate,'urlopen',lambda *a,**kw:io.BytesIO(b'vllm:num_preemptions_total{engine="0"} 0\n'))
    lock=threading.Lock();barrier=threading.Barrier(6);calls=[]
    def post(port,route,payload):
        if route=='collective_rpc':return dict(results=rows())
        mode=json.loads((tmp_path/'request_pipeline_mode.json').read_text());parallel=mode['phase']=='mixed6'
        assert mode['isolated'] is False and mode['token_budget']==1024
        assert payload['max_tokens']==2048 and 'min_tokens' not in payload and 'ignore_eos' not in payload
        if parallel:barrier.wait(timeout=5)
        n=3+payload['prompt'][0];choice=dict(index=0,token_ids=[2 if parallel and fault=='tokens' else 1]*n,
            text='natural',finish_reason='stop',logprobs=dict(top_logprobs=[{str(i):float(i) for i in range(5)} for _ in range(n)]))
        if parallel and fault=='logprob':choice['logprobs']['top_logprobs'][0]['0']=.0006
        count=2 if parallel and fault!='nomixed' else 1
        with lock:
            calls.append(mode['phase'])
            with (tmp_path/'request_pipeline_steps.jsonl').open('a') as stream:
                stream.write(json.dumps(mode|dict(total_tokens=count,scheduled={str(i):1 for i in range(count)},pipeline_batches=7))+'\n')
        return dict(choices=[choice],usage=dict(prompt_tokens=2,completion_tokens=n,prompt_tokens_details=dict(cached_tokens=int(parallel and fault=='cache'))))
    monkeypatch.setattr(candidate,'post',post)
    closed=[]
    class Observer:
        def __init__(self,*a,**kw):pass
        def start(self):pass
        def close(self):closed.append(True)
    for name in ('HardwareCollectors','Sampler','ServerSamples'):monkeypatch.setattr(metrics,name,Observer)
    monkeypatch.setattr(metrics,'wait_for_samples',lambda *a:None)
    spec=dict(data=str(data),data_sha256=candidate.sha(data),serving_gpu_uuids=[],pp_layer_partition=[])
    invoke=lambda:metrics.observe_campaign(lambda *a,**kw:candidate.screen(*a,**kw,spec=spec),[],
        dict(port=1,model='31b',minutes=10),tmp_path,None,[])
    if fault:
        with pytest.raises(ValueError):invoke()
        if fault!='nomixed':assert 'serial_after' not in calls
    else:
        result=invoke();assert result['frozen_natural_history_screen_passed'] and len(calls)==18
        assert result['maximum_actual_requests_per_model_batch']==2
        assert result['budget_exhausted'] is False and not result['full_quality_qualified'] and not result['sustained_50pct_qualified']
    assert len((tmp_path/'natural_pipeline/responses.jsonl').read_text().splitlines())==len(calls)
    assert len(closed)==3 and 'cleanup_after' in json.loads((tmp_path/'performance/window.json').read_text())


@pytest.mark.parametrize('failure',[False,True])
def test_private_binding_adaptation_is_restored_even_on_error(tmp_path,monkeypatch,failure):
    proof=tmp_path/'proof.json';proof.write_text(json.dumps(dict(short_batch_canary_qualified=True)))
    originals=candidate.base.configure,candidate.base.screen,candidate.base.PHASES
    class Boundary(Exception):pass
    def run(*a):
        assert candidate.base.configure is candidate.configure and candidate.base.screen is candidate.screen
        assert candidate.base.PHASES==candidate.PHASES
        if failure:raise Boundary
        return 'bounded'
    monkeypatch.setattr(candidate.base,'run',run)
    spec=dict(cast_batch_canary=str(proof),cast_batch_canary_sha256=candidate.sha(proof))
    if failure:
        with pytest.raises(Boundary):candidate.run(None,spec)
    else:assert candidate.run(None,spec)=='bounded'
    assert (candidate.base.configure,candidate.base.screen,candidate.base.PHASES)==originals
