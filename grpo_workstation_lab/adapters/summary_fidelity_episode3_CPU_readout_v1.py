"""Read actual episode3 complete JSONL prefixes; factual summary judgment stays manual."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
RUN=LAB/'experiments/LONG32KSUMMARYEPISODE3/base/attempt_02_seed_2026100302'


def sha(data):return hashlib.sha256(data).hexdigest()


def need(value,message):
    if not value:raise ValueError(message)


def snapshot(name):
    path=RUN/name
    if not path.exists():return [],{'path':str(path.relative_to(ROOT)),'exists':False}
    data=path.read_bytes();end=data.rfind(b'\n')+1;prefix=data[:end]
    return [json.loads(line) for line in prefix.splitlines() if line.strip()],{
        'path':str(path.relative_to(ROOT)),'exists':True,'complete_prefix_bytes':end,
        'complete_prefix_sha256':sha(prefix),'incomplete_tail_bytes':len(data)-end,
        'full_final_file_hash_claim':False}


def command_facts(source):
    commands={};facts=[]
    for row in source:
        message=row['message'];index=row['source_message_index']
        for call in message.get('tool_calls') or []:
            function=call.get('function',{})
            if function.get('name')=='bash':
                commands[call['id']]={'source_message_index':index,
                    'command':json.loads(function['arguments'])['command']}
        if message.get('role')=='tool':
            content=message.get('content') or '';match=re.match(r'\s*<returncode>(-?\d+)</returncode>',content)
            facts.append({'source_message_index':index,'tool_call_id':message.get('tool_call_id'),
                'command_source':commands.get(message.get('tool_call_id')),
                'exit_code':int(match.group(1)) if match else None,
                'source_content_chars':len(content),'source_content_sha256':sha(content.encode()),
                'output_tail':content[-1800:],'automatic_semantic_fidelity_pass':False})
    return facts


def inspect():
    rows={};proofs={}
    for name in ('context_requests.jsonl','context_events.jsonl','summary_projection_receipts_v1.jsonl',
        'actual_http_calls.jsonl','training_calls.jsonl','frozen_compactor_raw_calls.jsonl'):
        rows[name],proofs[name]=snapshot(name)
    requests=rows['context_requests.jsonl'];events=rows['context_events.jsonl'];commits=[]
    for event_row,event in enumerate(events):
        if event.get('event')!='compaction':continue
        need(event.get('mode')=='incremental','Episode3 must retain exact incremental compaction')
        chunks=[(i,x) for i,x in enumerate(requests) if x.get('request_kind')=='summary_chunk'
            and x.get('source_sha256')==event['source_sha256']
            and x.get('source_begin')==event['source_begin'] and x.get('source_end')==event['source_end']]
        chunks.sort(key=lambda pair:pair[1]['chunk_index']);text='';accepted=[]
        need(len(chunks)==event['chunks']>0,'Committed summary missing complete accepted chunks')
        for ordinal,(_,chunk) in enumerate(chunks):
            need(chunk['chunk_index']==ordinal and chunk['chunk_start']==len(text)
                and chunk['chunk_end']==len(text)+len(chunk['chunk_text'])
                and sha(chunk['chunk_text'].encode())==chunk['chunk_sha256'],'Chunk coverage/hash differs')
            matches=[x for x in events[:event_row] if x.get('event')=='summary_chunk_accepted'
                and x.get('chunk_id')==chunk['chunk_id'] and x.get('source_sha256')==event['source_sha256']]
            need(len(matches)==1 and matches[0]['chunk_sha256']==chunk['chunk_sha256'],'Accepted chunk evidence differs')
            accepted.append(matches[0]);text+=chunk['chunk_text']
        need(len(text)==event['source_chars'] and sha(text.encode())==event['source_sha256']
            and accepted[-1]['summary']==event['summary'],'Final source/last accepted summary commit differs')
        source=json.loads(text);need([x['source_message_index'] for x in source]==
            list(range(event['source_begin'],event['source_end'])),'Source index span differs')
        mapping=[x for x in rows['summary_projection_receipts_v1.jsonl'] if
            x['source_begin']==event['source_begin'] and x['source_end']==event['source_end']]
        need(len(mapping)==1 and mapping[0]['projected_source_sha256']==event['source_sha256']
            and mapping[0]['projected_source_chars']==len(text),'Projection receipt/source differs')
        following=next((x for x in requests[max(i for i,_ in chunks)+1:]
            if x.get('request_kind')=='agent'),None)
        marker={'role':'user','content':'Progress summary from prior interactions:\n'+event['summary']}
        reach=following is not None and following['messages'][2:3]==[marker]
        if following is not None:need(reach,'Committed summary absent from next agent prompt')
        http=[]
        if reach:
            for call in rows['actual_http_calls.jsonl']:
                if call.get('request_kind')!='agent':continue
                body=json.loads(call['request_body_utf8']);response=json.loads(call['response_body_utf8'])
                if body.get('messages')!=following['messages']:continue
                need(sha(call['request_body_utf8'].encode())==call['request_body_sha256']
                    and sha(call['response_body_utf8'].encode())==call['response_body_sha256']
                    and call['http_status']==200 and response['prompt_token_ids']==following['input_token_ids'],
                    'Next agent actual HTTP body/IDs differ')
                http.append({'ordinal':call['ordinal'],'request_body_sha256':call['request_body_sha256'],
                    'response_body_sha256':call['response_body_sha256']})
        commits.append({'source_event_row':event_row,'source_begin':event['source_begin'],
            'source_end':event['source_end'],'source_sha256':event['source_sha256'],
            'source_chars':len(text),'chunks':len(chunks),'committed_summary':event['summary'],
            'committed_summary_sha256':sha(event['summary'].encode()),'projection_receipt':mapping[0],
            'command_facts':command_facts(source),'complete_captured_projected_source_coverage':True,
            'raw_to_API_full_validation':'pending_terminal_shared_helper_validation',
            'next_agent_request_present':reach,'next_agent_segment_index':following['segment_index'] if reach else None,
            'next_agent_actual_HTTP200':bool(http),'next_agent_raw_HTTP':http,
            'manual_semantic_fidelity_status':'pending_independent_fact_to_summary_reading',
            'full_semantic_fidelity_qualified':False})
    return {'kind':'summary_fidelity_episode3_complete_prefix_CPU_readout_v1',
        'agent_calls':sum(x.get('request_kind')=='agent' for x in requests),
        'summary_requests':sum(x.get('request_kind')=='summary_chunk' for x in requests),
        'accepted_intermediate_chunks':sum(x.get('event')=='summary_chunk_accepted' for x in events),
        'actual_committed_summaries':len(commits),'commits':commits,'raw_complete_prefix_proofs':proofs,
        'reader_source_sha256':sha(Path(__file__).read_bytes()),'GPU_HTTP_Docker_service_actions':False,
        'canonical_matched_policy_qualified':False,'quality_or_learning_gain_claim':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path);args=parser.parse_args()
    report=inspect()
    if args.output:
        need(args.output.resolve().parent==LAB/'reports' and args.output.name.startswith('summary_fidelity_episode3_')
            and args.output.suffix=='.json','Create-only owned report path required')
        with args.output.open('x') as stream:json.dump(report,stream,sort_keys=True,indent=2);stream.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('commits','raw_complete_prefix_proofs')}
        if not args.output else {'output':str(args.output),'sha256':sha(args.output.read_bytes()),
            'actual_committed_summaries':report['actual_committed_summaries']}))
