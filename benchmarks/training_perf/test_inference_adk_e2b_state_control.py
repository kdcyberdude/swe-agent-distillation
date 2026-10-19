import copy
import io
import json
from types import SimpleNamespace

import pytest

import inference_adk_e2b_state_control as control
from test_inference_adk_e2b_eager_canary_v2 import evidence


@pytest.mark.parametrize('fault',[None,'eager','precision','seed','routing','ancestry','owner'])
def test_actual_identity_requires_original_compiled_policy(fault):
    reports,owners=evidence()
    for row in reports:row['enforce_eager']=False
    if fault=='eager':reports[0]['enforce_eager']=True
    elif fault=='precision':reports[0]['dtype']='torch.float16'
    elif fault=='seed':reports[0]['seed']=0
    elif fault=='routing':owners[0]['namespace_pids'][-1]=999
    elif fault=='ancestry':reports[0]['lineage'][0]['parent_pid']=999
    elif fault=='owner':owners.append(dict(owners[0],pid=9999,cgroup_sha256='unrelated'))
    if fault:
        with pytest.raises(ValueError):control.compiled_workers(reports,owners,control.native.UUIDS)
    else:assert [r['uuid'] for r in control.compiled_workers(reports,owners,control.native.UUIDS)]==list(reversed(control.native.UUIDS))


def fixture(tmp_path,monkeypatch,fault=None):
    requests=[];expected=[];events=[];workers=[dict(rank=i,uuid=u) for i,u in enumerate(control.native.UUIDS)]
    for index in [0,17,34,51,68,85]:
        payload=dict(model='gemma-4-E2B-it',prompt=[2,index],add_special_tokens=False,temperature=0.,seed=42,max_tokens=512,return_token_ids=True)
        requests.append(dict(dataset='gsm8k',index=index,rank=index%6,payload=payload))
        expected.append(dict(reply=dict(choices=[dict(index=0,token_ids=[77],text='CPU protocol fixture',finish_reason='stop')],usage=dict(prompt_tokens=2,completion_tokens=1,prompt_tokens_details=dict(cached_tokens=0)))))
    monkeypatch.setattr(control.identity,'identify',lambda *a:workers)
    monkeypatch.setattr(control,'urlopen',lambda *a,**kw:io.BytesIO(b'vllm:num_preemptions_total{engine="CPU_fixture"} '+(b'1' if fault=='preempt' else b'0')+b'\n'))
    def post(port,route,payload,rank=None):
        if route=='collective_rpc':
            assert len(events)==6 and payload==dict(method='e2b_native_state',args=[control.native.UUIDS[1],[2,85],[77]],timeout=120)
            path=tmp_path/'e2b_state/state.json';path.parent.mkdir();path.write_text('{}');events.append('snapshot');return None
        assert route=='v1/completions' and rank==payload['prompt'][-1]%6
        index=next(i for i,r in enumerate(requests) if r['payload']==payload);events.append(index)
        if fault=='HTTP' and index==0:raise ValueError('CPU fixture HTTP failure')
        reply=copy.deepcopy(expected[index]['reply'])
        if fault=='different' and index==5:reply['choices'][0]['token_ids']=[78]
        if fault=='cache' and index==5:reply['usage']['prompt_tokens_details']['cached_tokens']=1
        return reply
    monkeypatch.setattr(control,'post',post)
    if fault=='route':workers[0]['uuid'],workers[1]['uuid']=workers[1]['uuid'],workers[0]['uuid']
    return requests,expected,events


def test_capture_only_after_all_six_original_controls_reproduce(tmp_path,monkeypatch):
    requests,expected,events=fixture(tmp_path,monkeypatch)
    result=control.screen([],dict(model='gemma-4-E2B-it',port=1),tmp_path,None,clock=lambda:0,spec=dict(serving_gpu_uuids=control.native.UUIDS),context=(requests,expected,{}))
    assert events[-1]=='snapshot' and result['API_control_reproduced'] and result['read_only_state_captured']
    assert not result['full_quality_qualified'] and not result['valid_10minute_workload'] and not result['promoted']
    recorded=list(map(json.loads,(tmp_path/'api_state_control/requests.jsonl').read_text().splitlines()));assert recorded==requests


@pytest.mark.parametrize('fault',['different','route','preempt','cache','HTTP'])
def test_no_snapshot_or_promotion_from_changed_or_partial_control(tmp_path,monkeypatch,fault):
    requests,expected,events=fixture(tmp_path,monkeypatch,fault)
    args=([],dict(model='gemma-4-E2B-it',port=1),tmp_path,None)
    kwargs=dict(clock=lambda:0,spec=dict(serving_gpu_uuids=control.native.UUIDS),context=(requests,expected,{}))
    if fault=='different':
        result=control.screen(*args,**kwargs);assert not result['API_control_reproduced'] and not result['read_only_state_captured']
    else:
        with pytest.raises(ValueError):control.screen(*args,**kwargs)
    assert 'snapshot' not in events and not (tmp_path/'e2b_state/state.json').exists()
    if fault in ('cache','HTTP'):assert (tmp_path/'api_state_control/responses.jsonl').exists()


def test_unfinished_native_control_stops_before_new_API_engine(tmp_path,monkeypatch):
    baseline=tmp_path/'baseline.json';failure=tmp_path/'failure.json';native=tmp_path/'native.json';public=tmp_path/'public.json'
    baseline.write_text('{}');public.write_text('[]');failure.write_text(json.dumps(dict(completed=True,examples=6,native_correct_candidate_incorrect=[dict(dataset='gsm8k',index=85)])))
    native.write_text(json.dumps(dict(completed=False,exact_original_nine_response_control_reproduced=False,model_responses=8)))
    spec=dict(baseline_spec=str(baseline),baseline_spec_sha256=control.sha(baseline),API_failure=str(failure),API_failure_sha256=control.sha(failure),native_state_control=str(native),native_state_control_sha256=control.sha(native),public_input=str(public),public_input_sha256=control.sha(public))
    with pytest.raises(ValueError,match='reproducing native state'):control.contract(spec)
