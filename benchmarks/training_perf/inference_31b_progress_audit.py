"""Match recorded native steps to independently returned API replies."""
import hashlib
import json
from pathlib import Path

from inference_adk_flops import coefficients
from inference_31b_native_bounds import bounds as call_bounds
from inference_31b_progress_ids import request_for_response
from inference_31b_step_work import reconstruct,bounds


def read(path):return list(map(json.loads,path.read_text().splitlines()))


def prepare(directory,edge):
    source=directory/'mfu_step_progress.jsonl';raw=source.read_bytes()
    target=directory/('mfu_progress_'+edge+'.jsonl')
    if target.exists():
        data=target.read_bytes();assert raw.startswith(data),'Native progress log changed before its retained snapshot'
    else:
        data=raw;target.write_bytes(data)
    assert data.endswith(b'\n'),'Incomplete native progress record'
    events=list(map(json.loads,data.splitlines()))
    ids={row['request_id'] for event in events if event['type']=='scheduled' for row in event['requests']}
    config=json.loads((directory/'config.json').read_text())
    ledger=coefficients(json.loads((Path(config['model_dir'])/'config.json').read_text()))
    return events,ids,ledger,dict(snapshot=str(target),snapshot_sha256=hashlib.sha256(data).hexdigest())


def controls(directory):
    events,ids,ledger,proof=prepare(directory,'before_actors');replies={}
    for folder,expected in (('mtp_bootstrap',8),('natural_pipeline',18)):
        rows=read(directory/folder/'responses.jsonl');assert len(rows)==expected
        for row in rows:
            response=row['reply'];choice,=response['choices'];usage=response['usage']
            request_id=request_for_response(response['id'],ids);assert request_id not in replies
            assert usage['prompt_tokens_details']['cached_tokens']==0
            replies[request_id]=dict(prompt_tokens=usage['prompt_tokens'],generated_tokens=usage['completion_tokens'],
                token_ids=choice['token_ids'],before_ns=row['before_ns'],after_ns=row['after_ns'])
    entries=reconstruct(ledger,events,replies);assert len(replies)==26
    proof.update(qualified=True,completed_control_API_responses=26,exact_API_token_sequences_conserved=True,
        original_integer_FLOP_ledger_conserved=True,useful_FLOPs=sum(row['useful_FLOPs'] for row in entries),
        scope='Fresh26 API token sequences/usage and causal request intervals exactly match native callback commits. No performance qualification.')
    (directory/'mfu_progress_control_gate.json').write_text(json.dumps(proof,indent=2)+'\n')
    return proof


def native(directory,result):
    events,ids,ledger,proof=prepare(directory,'after_actors');starts={};finishes={};replies={}
    for path in sorted((directory/'episodes').glob('*/provider_calls.jsonl')):
        for row in read(path):
            key=path.parent.name+':'+str(row['call_id'])
            if row['type']=='start':
                assert key not in starts;starts[key]=row
            elif row['type']=='finish':
                assert key not in finishes;finishes[key]=row
    assert finishes and finishes.keys()<=starts.keys()
    for key,finish in finishes.items():
        start=starts[key];usage=finish['usage'];assert not finish['streaming']
        request_id=request_for_response(finish['response_id'],ids);assert request_id not in replies
        assert usage['prompt_tokens']==start['prompt_tokens'] and usage['prompt_tokens_details']['cached_tokens']==0
        replies[request_id]=dict(prompt_tokens=usage['prompt_tokens'],generated_tokens=usage['completion_tokens'],
            before_ns=start['model_started_ns'],after_ns=finish['finished_ns'])
    entries=reconstruct(ledger,events,replies)
    begin=round(result['measured_start_monotonic']*10**9);end=round(result['measured_end_monotonic']*10**9)
    assert end-begin==120*10**9
    work=bounds(entries,begin,end);old=call_bounds(starts,finishes,ledger,begin/1e9,end/1e9)
    assert old['useful_FLOPs_lower']<=work['useful_FLOPs_lower']<=work['useful_FLOPs_upper_completed_API']<=old['useful_FLOPs_upper']
    peak=1124100000000000
    proof.update(qualified=True,matched_completed_native_API_responses=len(replies),
        every_completed_native_API_count_and_FLOP_total_conserved=True,old_call_work_bounds=old,
        step_work_bounds=work,MFU_lower_pct=100*work['useful_FLOPs_lower']*10**9/(peak*(end-begin)),
        MFU_upper_completed_API_pct=100*work['useful_FLOPs_upper_completed_API']*10**9/(peak*(end-begin)),
        old_bounds_contain_new_bounds=True,
        scope='Native accepted API work recorded per dispatch/commit. Only completed API requests enter; whole steps must fit inside the interval for lower credit. Rejected/draft/padded/cancelled/unmatched work earns no credit. Original client-call bounds retained; no uniform prorating or changed FLOP denominator. This120s observation does not qualify600/all10/near32K/fullquality.')
    (directory/'mfu_progress_native_gate.json').write_text(json.dumps(proof,indent=2)+'\n')
    path=directory/'mfu_native_accepted_steps.jsonl';text=''.join(json.dumps(row)+'\n' for row in entries)
    if path.exists():assert path.read_text()==text
    else:path.write_text(text)
    return proof
