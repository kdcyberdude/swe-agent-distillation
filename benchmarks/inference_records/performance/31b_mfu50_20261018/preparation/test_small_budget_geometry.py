import pytest

from small_budget_frozen_audit import geometry


def fixture():
    prompts=[list(range(513+i*16)) for i in range(6)]
    responses=[];steps=[]
    for phase in ('serial_before','isolated6','serial_after'):
        budget=256 if phase=='isolated6' else 1024
        def row(scheduled,pure=()):
            return dict(phase=phase,isolated=True,speculative=True,pipeline_batches=7,
                token_budget=budget,native_scheduled_token_capacity=1024,engine_capacity=2048,
                total_tokens=sum(scheduled.values()),scheduled=scheduled,pure_decode_request_ids=pure,
                consecutive_coalesced_empty_steps=0,coalesced_empty=False)
        for i,prompt in enumerate(prompts):
            identifier=f'{phase}_{i}'
            responses.append(dict(phase=phase,session=i,reply=dict(id=identifier)))
            for offset in range(0,len(prompt),budget):
                steps.append(row({identifier+'-0-x':min(budget,len(prompt)-offset)}))
        keys=[f'{phase}_{i}-0-x' for i in (0,1)]
        steps.append(row(dict.fromkeys(keys,5),keys))
    return prompts,responses,steps


def test_same_original_prompts_covered_at_each_phase_cap():
    result=geometry(*fixture())
    assert result['verified'] and result['phase_actual_two_by_five_batches']==dict.fromkeys(('serial_before','isolated6','serial_after'),1)


def test_missing_prompt_chunk_and_mixed_prefill_rejected():
    prompts,responses,steps=fixture()
    with pytest.raises(AssertionError):geometry(prompts,responses,steps[1:])
    steps[6]['scheduled']={'isolated6_0-0-x':128,'isolated6_1-0-x':128}
    with pytest.raises(AssertionError):geometry(prompts,responses,steps)
