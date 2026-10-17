import copy
import io
import json

import pytest

import inference_adk_qwen_eager_matched as probe


@pytest.mark.parametrize('fault',[None,'wrong_worker','inactive_stage','native_dispatch','different_tokens'])
def test_effective_api_selectors_and_actual_dispatch_gate(tmp_path,monkeypatch,fault):
    uuids=['GPU-'+str(i) for i in range(6)];enabled=False;hits=[0]*6;phases=[]
    def rpc(request,timeout):
        nonlocal enabled
        payload=json.loads(request.data);assert payload['method']=='mirage_quality_set';enabled=payload['args'][0]
        rows=[dict(uuid=str(i),rank=i,worker_class='QwenMirageQualityWorker',enabled=enabled,hits=dict(actual=hits[i])) for i in range(6)]
        if fault=='wrong_worker':rows[0]['worker_class']='QwenMirageWorker'
        return io.BytesIO(json.dumps(dict(results=rows)).encode())
    monkeypatch.setattr(probe,'urlopen',rpc)
    reply=dict(reply=dict(choices=[dict(token_ids=[17]*128,logprobs=dict(top_logprobs=[{'token_id:17':-.1}]*128))],
        usage=dict(prompt_tokens_details=dict(cached_tokens=0))))
    def phase(selected,config,directory,worker,*,clock,spec):
        phases.append(directory.name);folder=directory/'matched_screen';folder.mkdir()
        for name,_ in probe.POLICIES:
            rows=[copy.deepcopy(reply) for _ in range(18)]
            if fault=='different_tokens' and enabled:rows[0]['reply']['choices'][0]['token_ids'][0]=18
            (folder/(name+'.json')).write_text(json.dumps(dict(wall_seconds=3 if enabled else 4,responses=rows)))
        if enabled:
            for i in range(6):hits[i]+=0 if fault=='inactive_stage' and i==0 else 1
        elif fault=='native_dispatch':hits[0]+=1
    monkeypatch.setattr(probe,'phase_screen',phase)
    if fault:
        with pytest.raises(ValueError):probe.screen([],dict(port=1),tmp_path,None,clock=lambda:0,spec=dict(serving_gpu_uuids=uuids))
        assert len(phases)<=3
    else:
        result=probe.screen([],dict(port=1),tmp_path,None,clock=lambda:0,spec=dict(serving_gpu_uuids=uuids))
        assert phases==['native_before','mirage','native_after'] and result['paired_frozen_screen_passed'] and result['positive_gain_in_all_policies']
        assert all(r['conservative_gain']==pytest.approx(4/3) for r in result['comparisons'].values())
        assert not any(result['device_counter_delta']['native_before'].values()) and not any(result['device_counter_delta']['native_after'].values())
