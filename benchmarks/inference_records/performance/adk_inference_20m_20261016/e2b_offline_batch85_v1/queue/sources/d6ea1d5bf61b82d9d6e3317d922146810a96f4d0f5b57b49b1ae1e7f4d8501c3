import copy

import pytest

from inference_adk_e2b_batch_control import choices


def test_batched_choice_identity_and_aggregate_work_are_required():
    prompts=[[1,2],[3]]
    reply=dict(choices=[dict(index=i,token_ids=[10+i],finish_reason='stop') for i in (1,0)],
        usage=dict(prompt_tokens=3,completion_tokens=2,prompt_tokens_details=dict(cached_tokens=0)))
    assert [r['index'] for r in choices(reply,prompts)]==[0,1]
    for change in ('duplicate','missing','prompt_work','completion_work','cached','over_limit'):
        bad=copy.deepcopy(reply)
        if change=='duplicate':bad['choices'][1]['index']=1
        elif change=='missing':bad['choices'].pop()
        elif change=='prompt_work':bad['usage']['prompt_tokens']=2
        elif change=='completion_work':bad['usage']['completion_tokens']=1
        elif change=='cached':bad['usage']['prompt_tokens_details']['cached_tokens']=1
        else:
            bad['choices'][0]['token_ids']=[1]*513;bad['usage']['completion_tokens']=514
        with pytest.raises(ValueError):choices(bad,prompts)
