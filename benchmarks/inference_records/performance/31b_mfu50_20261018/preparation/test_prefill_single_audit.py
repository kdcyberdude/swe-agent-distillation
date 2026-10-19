import copy

import pytest

from audit_prefill_single_history import reconstruct


def fixture():
    responses=[];steps=[]
    for phase in ('serial_before','mixed6'):
        for i in range(6):
            key=f'{phase}-{i}-0-native'
            responses.append(dict(phase=phase,session=i,reply=dict(id=f'{phase}-{i}')))
            steps.append(dict(phase=phase,total_tokens=2,scheduled={key:2},isolated=False,
                prefill_guard_enabled=phase=='mixed6',used_single_request_schedule=phase=='mixed6',
                scheduled_prefill_ids=[key],token_state_before={key:dict(computed=0,prompt=2)}))
        if phase=='mixed6':
            selected={f'{phase}-{i}-0-native':1 for i in range(6)}
            steps.append(dict(phase=phase,total_tokens=6,scheduled=selected,isolated=False,
                prefill_guard_enabled=True,used_single_request_schedule=False,scheduled_prefill_ids=[],
                token_state_before={k:dict(computed=2,prompt=2) for k in selected}))
    return [[1,2]]*6,responses,steps


@pytest.mark.parametrize('fault',[None,'mixed_prefill','false_counter','no_decode_batch','chunk_change'])
def test_independent_cumulative_admission_proof(fault):
    prompts,replies,steps=fixture()
    if fault=='false_counter':steps[6]['token_state_before'][next(iter(steps[6]['scheduled']))]['computed']=1
    if fault=='mixed_prefill':
        steps[6]['scheduled'].update(steps[7]['scheduled']);steps[6]['token_state_before'].update(steps[7]['token_state_before'])
        steps[6]['scheduled_prefill_ids']+=steps[7]['scheduled_prefill_ids'];steps[6]['total_tokens']=4
    if fault=='no_decode_batch':steps.pop()
    if fault=='chunk_change':
        first=steps[6];key=next(iter(first['scheduled']));first['total_tokens']=1;first['scheduled'][key]=1
        second=copy.deepcopy(first);second['token_state_before'][key]['computed']=1;steps.insert(7,second)
    if fault in ('mixed_prefill','false_counter'):
        with pytest.raises(AssertionError):reconstruct(prompts,replies,steps)
    else:
        report=reconstruct(prompts,replies,steps)
        assert report['qualified']==(fault is None)
        assert report['cumulative_input_counts_independently_reconstructed']
