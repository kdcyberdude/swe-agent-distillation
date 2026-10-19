import copy
import json
from types import SimpleNamespace as S

import pytest

from inference_adk_flops import request_flops
from inference_31b_step_progress import StepProgress
from inference_31b_step_work import cumulative,reconstruct,bounds
from inference_31b_progress_runtime import patch

LEDGER=dict(projections_per_query=7,head_per_sample=11,attention=[dict(flops_per_pair=2,window=2),
    dict(flops_per_pair=3,window=None)],gdn_matrix_per_query=0,gdn_conv_channels=0,gdn_conv_kernel=0)


def oracle(prompt,generated):
    return sum(7+2*min(position+1,2)+3*(position+1) for position in range(prompt+generated-1))+11*generated


def events(tmp_path):
    path=tmp_path/'events.jsonl';recorder=StepProgress(path)
    request=S(num_prompt_tokens=5,output_token_ids=[]);requests={'cpu':request}
    for step,n,new in ((1,3,[]),(2,2,[7]),(3,5,[8,9,10])):
        output=S(num_scheduled_tokens={'cpu':n},preempted_req_ids=[])
        recorder.scheduled(output,requests,begin_ns=20*step-10,end_ns=20*step-9,step=step,phase='CPU')
        context=recorder.before_update(output,requests)
        request.output_token_ids.extend(new)
        if step==3:del requests['cpu'] # Native finished-request deletion preserves the observed object.
        recorder.completed(context,begin_ns=20*step-1,end_ns=20*step)
    assert not recorder.pending
    return list(map(json.loads,path.read_text().splitlines()))


def reply():return dict(cpu=dict(prompt_tokens=5,generated_tokens=4,before_ns=0,after_ns=70,token_ids=[7,8,9,10]))


def test_exact_API_conservation_credits_no_rejected_queries(tmp_path):
    recorded=events(tmp_path);rows=reconstruct(LEDGER,recorded,reply())
    assert [row['useful_FLOPs'] for row in rows]==[49,60,129]
    assert sum(row['useful_FLOPs'] for row in rows)==oracle(5,4)==request_flops(LEDGER,5,0,4)['total']
    assert sum(row['prefill_tokens'] for row in rows)==5
    assert sum(row['decode_queries'] for row in rows)==3 # The first sample belongs to prefill.
    result=bounds(rows,0,70)
    assert result['useful_FLOPs_lower']==result['useful_FLOPs_upper_completed_API']==238


def test_crossing_step_bounds_are_conservative_without_prorating(tmp_path):
    rows=reconstruct(LEDGER,events(tmp_path),reply());result=bounds(rows,25,55)
    assert result['useful_FLOPs_lower']==60
    assert result['useful_FLOPs_upper_completed_API']==189
    assert result['credited_prefill_tokens']==2 and result['credited_decode_queries']==0


def test_cancelled_unmapped_calls_earn_nothing(tmp_path):
    assert reconstruct(LEDGER,events(tmp_path),{})==[]
    result=bounds([],0,70)
    assert result['useful_FLOPs_lower']==result['useful_FLOPs_upper_completed_API']==0


@pytest.mark.parametrize('prompt,generated',[(1,1),(1,5),(2,1),(7,17),(1025,4)])
def test_original_matrix_ledger_matches_exhaustive_query_oracle(prompt,generated):
    assert cumulative(LEDGER,prompt,prompt,generated)==oracle(prompt,generated)
    assert cumulative(LEDGER,prompt,0,0)==0
    for prefix in (1,prompt):
        assert cumulative(LEDGER,prompt,prefix,0)==sum(7+2*min(position+1,2)+3*(position+1) for position in range(prefix))


@pytest.mark.parametrize('poison',['tokens','usage','prompt','clock','prefill_position','first_sample','preemption'])
def test_inconsistent_independent_evidence_is_rejected(tmp_path,poison):
    recorded=events(tmp_path);replies=reply()
    if poison=='tokens':replies['cpu']['token_ids']=[7,8,9,99]
    elif poison=='usage':replies['cpu']['generated_tokens']=3
    elif poison=='prompt':replies['cpu']['prompt_tokens']=6
    elif poison=='clock':replies['cpu']['before_ns']=11
    elif poison=='prefill_position':recorded[2]['requests'][0]['prefill_start']=4
    elif poison=='first_sample':recorded[3]['requests'][0].update(generated_after=2,accepted_token_ids=[7,99])
    else:recorded.insert(0,dict(type='invalid',reason='Native preemption'))
    with pytest.raises(AssertionError):reconstruct(LEDGER,recorded,replies)


def test_private_runtime_patch_only_adds_response_id(tmp_path):
    source="""def record(response,usage,kwargs,episode):
    append(episode / 'provider_calls.jsonl', dict(type='finish', call_id=1,
        finished_ns=123, usage=usage.model_dump(mode='json') if usage else None,
        streaming=bool(kwargs.get('stream'))))
    return response
"""
    changed=patch(source);seen=[];namespace=dict(append=lambda path,row:seen.append((path,row)))
    exec(changed,namespace);response=S(id='chatcmpl-native');kwargs=dict(stream=False)
    assert namespace['record'](response,None,kwargs,tmp_path) is response
    assert seen==[(tmp_path/'provider_calls.jsonl',dict(type='finish',call_id=1,finished_ns=123,
        usage=None,streaming=False,response_id='chatcmpl-native'))]
    assert kwargs==dict(stream=False)
    with pytest.raises(AssertionError):patch(changed)


@pytest.mark.parametrize('response_id,request_id',[
    ('chatcmpl-cpu','chatcmpl-cpu-0123abcd'),('cmpl-cpu','cmpl-cpu-0-0123abcd'),
])
def test_single_choice_native_response_ID_conventions(response_id,request_id):
    from inference_31b_progress_ids import request_for_response
    assert request_for_response(response_id,['unrelated',request_id])==request_id
    with pytest.raises(ValueError):request_for_response(response_id,[])
    with pytest.raises(ValueError):request_for_response(response_id,[request_id,request_id[:-8]+'deadbeef'])


def test_response_ID_matching_rejects_other_prompt_indices_and_unknown_forms():
    from inference_31b_progress_ids import request_for_response
    for response_id,request_ids in ((None,[]),('unknown',[]),('cmpl-cpu',['cmpl-cpu-1-0123abcd']),
            ('chatcmpl-cpu',['chatcmpl-cpu_0-0123abcd'])):
        with pytest.raises(ValueError):request_for_response(response_id,request_ids)
