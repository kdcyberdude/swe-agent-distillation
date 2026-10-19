"""Conserve original API useful FLOPs across recorded native commits."""
from inference_adk_flops import request_flops


def cumulative(ledger,prompt,prefilled,generated):
    assert 0<=prefilled<=prompt and generated>=0
    if generated:
        assert prefilled==prompt
        return request_flops(ledger,prompt,0,generated)['total']
    if prefilled==0:return 0
    return request_flops(ledger,prefilled,0,1)['total']-ledger['head_per_sample']


def reconstruct(ledger,events,replies):
    scheduled={};states={};entries=[]
    for event in events:
        assert event['type']!='invalid',event
        if event['type']=='scheduled':
            assert event['step'] not in scheduled
            assert event['begin_ns']<=event['end_ns']
            scheduled[event['step']]=event
            continue
        assert event['type']=='completed'
        issued=scheduled.pop(event['step']);assert issued['end_ns']<=event['begin_ns']<=event['end_ns']
        done={row['request_id']:row for row in event['requests']}
        assert len(done)==len(event['requests'])==len(issued['requests'])
        for row in issued['requests']:
            request_id=row['request_id'];result=done[request_id]
            if request_id not in replies or not result['available']:continue
            prompt=row['prompt_tokens'];state=states.setdefault(request_id,dict(prompt=prompt,prefilled=0,generated=0,tokens=[]))
            assert state['prompt']==prompt and result['generated_before']==state['generated']
            assert row['prefill_start']==state['prefilled']
            assert 0<=row['prefill_tokens']<=row['scheduled_tokens']
            before=cumulative(ledger,prompt,state['prefilled'],state['generated'])
            old_generated=state['generated'];state['prefilled']+=row['prefill_tokens']
            state['generated']=result['generated_after'];accepted=result['accepted_token_ids']
            if row['prefill_tokens']:
                assert old_generated==0
                assert state['generated']==int(state['prefilled']==prompt)
            elif state['generated']:
                assert old_generated>=1
            assert 0<=state['generated']-old_generated==len(accepted)<=row['scheduled_tokens']
            state['tokens'].extend(accepted)
            after=cumulative(ledger,prompt,state['prefilled'],state['generated']);assert after>=before
            entries.append(dict(request_id=request_id,step=event['step'],begin_ns=issued['begin_ns'],end_ns=event['end_ns'],
                useful_FLOPs=after-before,prefill_tokens=row['prefill_tokens'],
                decode_queries=max(0,state['generated']-1)-max(0,old_generated-1)))
    # Only calls independently completed through the original API earn credit.
    # Cancelled, aborted, pending and unmapped calls remain uncredited.
    for request_id,reply in replies.items():
        state=states[request_id]
        assert state['prefilled']==state['prompt']==reply['prompt_tokens']
        assert state['generated']==reply['generated_tokens']==len(state['tokens'])
        if 'token_ids' in reply:assert state['tokens']==reply['token_ids']
        rows=[entry for entry in entries if entry['request_id']==request_id]
        assert sum(row['useful_FLOPs'] for row in rows)==request_flops(ledger,reply['prompt_tokens'],0,reply['generated_tokens'])['total']
        assert all(reply['before_ns']<=row['begin_ns']<=row['end_ns']<=reply['after_ns'] for row in rows)
    return [entry for entry in entries if entry['request_id'] in replies]


def bounds(entries,begin_ns,end_ns):
    assert type(begin_ns) is type(end_ns) is int and begin_ns<end_ns
    contained=[entry for entry in entries if begin_ns<=entry['begin_ns'] and entry['end_ns']<=end_ns]
    overlapping=[entry for entry in entries if entry['begin_ns']<end_ns and begin_ns<entry['end_ns']]
    return dict(useful_FLOPs_lower=sum(row['useful_FLOPs'] for row in contained),
        useful_FLOPs_upper_completed_API=sum(row['useful_FLOPs'] for row in overlapping),
        credited_prefill_tokens=sum(row['prefill_tokens'] for row in contained),
        credited_decode_queries=sum(row['decode_queries'] for row in contained),
        completely_contained_steps=len(contained),overlapping_steps=len(overlapping))
