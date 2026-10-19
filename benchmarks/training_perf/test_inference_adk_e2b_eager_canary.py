import io
import json

import pytest

import inference_adk_e2b_eager_canary as canary
from gpu_queue import UUIDS


@pytest.mark.parametrize('failure',[None,'loss','repeat','work'])
def test_known_losses_sticky_mapping_repeat_and_partial_retention(tmp_path,monkeypatch,failure):
    cases=canary.INDICES;data=dict(gsm8k=[dict(answer='#### 1') for _ in range(409)])
    inputs=[dict(dataset='gsm8k',index=i,prompt_token_ids=[i,2]) for i in cases]
    stock={('gsm8k',i):dict(token_ids=[1]) for i in cases};scores={k:True for k in stock}
    uuids=[UUIDS[i] for i in [2,3,4,0,1,5]];calls=[]
    monkeypatch.setattr(canary,'actual_workers',lambda u:[])
    monkeypatch.setattr(canary,'urlopen',lambda *a,**k:io.BytesIO(b'vllm:num_preemptions_total{engine="0"} 0\n'))
    def post(port,path,payload,rank):
        i=payload['prompt'][0];calls.append((i,rank))
        assert uuids[rank]==UUIDS[i%6] and payload['max_tokens']==512 and payload['seed']==42 and payload['temperature']==0 and 'logprobs' not in payload
        wrong=failure=='loss' and i==85
        changed=failure=='repeat' and len(calls)>6 and i==85
        return dict(choices=[dict(index=0,token_ids=[2] if wrong or changed else [1],text='#### 2' if wrong else '#### 1',finish_reason='stop')],
            usage=dict(prompt_tokens=2,completion_tokens=1,prompt_tokens_details=dict(cached_tokens=int(failure=='work'))))
    monkeypatch.setattr(canary,'post',post)
    args=([],dict(model='e2b',port=1),tmp_path,None)
    kwargs=dict(clock=lambda:0.,spec=dict(serving_gpu_uuids=uuids),context=(data,inputs,stock,scores))
    if failure=='work':
        with pytest.raises(ValueError,match='batch work'):canary.screen(*args,**kwargs)
        assert len((tmp_path/'eager_canary/responses.jsonl').read_text().splitlines())==6
        assert not (tmp_path/'eager_canary/result.json').exists()
    else:
        result=canary.screen(*args,**kwargs)
        assert result['short_gate_passed'] is (failure is None)
        assert result['completed_responses']==(6 if failure=='loss' else 12)
        assert not result['full_quality_qualified']
        if failure=='loss':assert result['native_correct_candidate_incorrect']==[dict(repeat=0,index=85)]
    assert {rank for i,rank in calls[:6]}==set(range(6))


def test_actual_dense_engine_mapping_requires_all_original_ranks(monkeypatch):
    lines=[f'{u}, {100+i}, VLLM::EngineCore_DP{i}' for i,u in enumerate(UUIDS)]
    monkeypatch.setattr(canary.subprocess,'check_output',lambda *a,**k:'\n'.join(lines))
    assert len(canary.actual_workers(UUIDS))==6
    lines[-1]=f'{UUIDS[-1]}, 105, VLLM::EngineCore_DP0'
    with pytest.raises(ValueError,match='mapping'):canary.actual_workers(UUIDS)


def test_eager_policy_requires_closed_control_and_fixed_engine_memory(tmp_path,monkeypatch):
    proof=tmp_path/'closed.json';good=dict(completed=True,zero_request_preemptions=True,native_correct_candidate_incorrect=[])
    proof.write_text(json.dumps(good));calls=[];old_screen=canary.original.screen
    monkeypatch.setattr(canary.original,'run',lambda *a:calls.append(a))
    spec=dict(offline_control=str(proof),offline_control_sha256=canary.sha(proof),overrides=dict(model='gemma-4-E2B-it',
        tensor_parallel=1,pipeline_parallel=1,data_parallel=6,context_length=32768,gpu_memory_utilization=.8,
        vllm_extra_args=['--enforce-eager','--seed','42','--max-num-seqs','6']))
    try:
        canary.run(None,spec);assert len(calls)==1
        spec['overrides']['gpu_memory_utilization']=.9
        with pytest.raises(ValueError,match='original-memory'):canary.run(None,spec)
        spec['overrides']['gpu_memory_utilization']=.8
        proof.write_text(json.dumps(good|dict(native_correct_candidate_incorrect=[dict(index=85)])))
        spec['offline_control_sha256']=canary.sha(proof)
        with pytest.raises(ValueError,match='closed original'):canary.run(None,spec)
    finally:canary.original.screen=old_screen
