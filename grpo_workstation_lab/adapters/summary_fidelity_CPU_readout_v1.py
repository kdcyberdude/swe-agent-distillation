"""CPU-only actual summary source/commit/reach evidence; semantic reading is separate."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
sys.path.insert(0,str(ROOT/'benchmarks'))
from resum_context import summary_evidence_error
ALLOWED=(LAB/'experiments/LONG32KSUMMARYEPISODE2/base/attempt_01_seed_2026100302',
    LAB/'experiments/CONTROLLEDRESUM4090PANEL1/episodes/task_004_fastapi_14873/summary32k/attempt_04_seed_42')


def digest(data):return hashlib.sha256(data).hexdigest()


def need(value,message):
    if not value:raise ValueError(message)


def snapshot(path):
    if not path.exists():return [],{'path':str(path.relative_to(ROOT)),'exists':False}
    data=path.read_bytes();end=data.rfind(b'\n')+1;complete=data[:end]
    rows=[json.loads(line) for line in complete.splitlines() if line.strip()]
    return rows,{'path':str(path.relative_to(ROOT)),'exists':True,'complete_prefix_bytes':end,
        'complete_prefix_sha256':digest(complete),'complete_rows':len(rows),
        'incomplete_tail_bytes':len(data)-end,'full_final_file_hash_claim':False}


def command_results(source):
    commands={};results=[]
    for row in source:
        message=row['message'];index=row['source_message_index']
        for call in message.get('tool_calls') or []:
            function=call.get('function') or {}
            if function.get('name')=='bash':
                arguments=json.loads(function['arguments'])
                commands[call['id']]={'source_message_index':index,'command':arguments['command']}
        if message.get('role')=='tool':
            content=message.get('content') or '';text=content.lstrip();code=None
            if text.startswith('<returncode>'):
                stop=text.find('</returncode>')
                if stop>=0:code=int(text[len('<returncode>'):stop])
            results.append({'source_message_index':index,'tool_call_id':message.get('tool_call_id'),
                'command_source':commands.get(message.get('tool_call_id')),'exit_code':code,
                'source_content_sha256':digest(content.encode()),'semantic_interpretation':'not_automatically_classified'})
    return results


def inspect(run):
    run=Path(run).resolve();need(run in ALLOWED,'Only prespecified actual validation runs permitted')
    rows={};proofs={}
    for name in ('context_requests.jsonl','context_events.jsonl','actual_http_calls.jsonl','training_calls.jsonl'):
        rows[name],proofs[name]=snapshot(run/name)
    requests=rows['context_requests.jsonl'];events=rows['context_events.jsonl'];compactions=[]
    trajectory=None;trajectory_path=run/'trajectory.json'
    if trajectory_path.exists():
        raw=trajectory_path.read_bytes()
        try:trajectory=json.loads(raw)['messages']
        except json.JSONDecodeError:pass
        proofs['trajectory.json']={'path':str(trajectory_path.relative_to(ROOT)),
            'captured_bytes':len(raw),'captured_sha256':digest(raw),'complete_JSON_observed':trajectory is not None,
            'full_final_file_hash_claim':False}
    for event_index,event in enumerate(events):
        if event.get('event')!='compaction':continue
        need(event.get('mode')=='incremental','All-source incremental commit required')
        matches=[(i,x) for i,x in enumerate(requests) if x.get('request_kind')=='summary_chunk'
            and x.get('source_sha256')==event['source_sha256']
            and x.get('source_begin')==event['source_begin'] and x.get('source_end')==event['source_end']]
        matches.sort(key=lambda pair:pair[1]['chunk_index']);text='';cursor=0;accepted=[]
        need(len(matches)==event['chunks']>0,'Exact committed source chunks required')
        for ordinal,(_,chunk) in enumerate(matches):
            need(chunk['chunk_index']==ordinal and chunk['chunk_start']==cursor and
                chunk['chunk_end']-cursor==len(chunk['chunk_text']) and
                digest(chunk['chunk_text'].encode())==chunk['chunk_sha256'],'Source chunk coverage/hash differs')
            need(len(chunk['input_token_ids'])==chunk['input_tokens'] and
                chunk['input_tokens']+chunk['max_tokens']<=32768,'Compactor combined token ceiling differs')
            observed=[x for x in events[:event_index] if x.get('event')=='summary_chunk_accepted'
                and x.get('chunk_id')==chunk['chunk_id'] and x.get('source_sha256')==event['source_sha256']]
            need(len(observed)==1 and observed[0]['chunk_sha256']==chunk['chunk_sha256'],
                'Exact accepted source chunk receipt required')
            accepted.append(observed[0]);cursor=chunk['chunk_end'];text+=chunk['chunk_text']
        need(cursor==event['source_chars'] and digest(text.encode())==event['source_sha256'],
            'Original all-source JSON coverage/hash differs')
        source=json.loads(text);need([x['source_message_index'] for x in source]==
            list(range(event['source_begin'],event['source_end'])),'Source index coverage differs')
        if trajectory is not None:
            need([x['message'] for x in source]==trajectory[event['source_begin']:event['source_end']],
                'Compactor source differs from durable original trajectory')
        need(accepted[-1]['summary']==event['summary'],'Committed summary differs from last accepted chunk')
        guard=summary_evidence_error(event['summary'],[x['message'] for x in source])
        following=next((x for x in requests[max(i for i,_ in matches)+1:]
            if x.get('request_kind')=='agent'),None)
        reach={'next_agent_request_present':following is not None,'actual_next_agent_HTTP200':False}
        if following is not None:
            marker='Progress summary from prior interactions:\n'+event['summary']
            need(any(x.get('content')==marker for x in following['messages']),
                'Exact committed summary absent from next agent working messages')
            need(len(following['input_token_ids'])==following['input_tokens'] and
                following['input_tokens']+following['max_tokens']<=32768,'Next agent combined ceiling differs')
            raw=[]
            for call in rows['actual_http_calls.jsonl']:
                if call.get('request_kind')!='agent':continue
                body=json.loads(call['request_body_utf8'])
                if body.get('messages')!=following['messages'] or body.get('max_tokens')!=following['max_tokens']:continue
                need(digest(call['request_body_utf8'].encode())==call['request_body_sha256'] and
                    digest(call['response_body_utf8'].encode())==call['response_body_sha256'],'Actual raw HTTP hash differs')
                response=json.loads(call['response_body_utf8'])
                need(call['origin']=='actual_loopback_HTTP' and call['http_status']==200 and
                    response.get('prompt_token_ids')==following['input_token_ids'],'Actual next agent request evidence differs')
                raw.append({'ordinal':call['ordinal'],'request_body_sha256':call['request_body_sha256'],
                    'response_body_sha256':call['response_body_sha256']})
            reach.update(exact_summary_in_next_agent_messages=True,next_agent_segment_index=following['segment_index'],
                input_tokens=following['input_tokens'],max_tokens=following['max_tokens'],
                actual_next_agent_HTTP200=bool(raw),raw_HTTP_receipts=raw)
        compactions.append({'source_event_row':event_index,'source_begin':event['source_begin'],
            'source_end':event['source_end'],'source_sha256':event['source_sha256'],'source_chars':cursor,
            'chunks':len(matches),'exact_all_source_coverage':True,'exact_last_chunk_commit':True,
            'original_source_matches_durable_trajectory':True if trajectory is not None else None,
            'frozen_timeout_guard_error':guard,'frozen_timeout_guard_passed':guard is None,
            'frozen_guard_proves_full_semantics':False,'committed_summary':event['summary'],
            'committed_summary_sha256':digest(event['summary'].encode()),'original_source_messages':source,
            'original_tool_command_results':command_results(source),'next_agent_reach':reach,
            'factual_reading_status':'pending_independent_manual_source_to_summary_reading',
            'full_semantic_fidelity_qualified':False})
    sources={str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in (Path(__file__),ROOT/'benchmarks/resum_context.py')}
    return {'kind':'summary_fidelity_actual_CPU_readout_v1','run_dir':str(run),'actual_compactions':len(compactions),
        'status':'actual_committed_compactions_extracted' if compactions else 'no_actual_committed_compaction_yet',
        'compactions':compactions,'source_sha256':sources,'raw_complete_prefix_proofs':proofs,
        'GPU_HTTP_Docker_service_actions':False,'canonical_matched_policy_qualified':False,
        'full_semantic_fidelity_qualified':False,'population_or_general_quality_claim':False,
        'limitations':['Source coverage and timeout guard do not prove factual fidelity.',
            'The semantic review must cite exact source messages and summary assertions; no automatic pass substitutes for it.',
            'Live JSONL proofs bind only the recorded complete byte prefix; later suffix appends are permitted.',
            'No reference patches, verifier internals or acting-model prompts are used.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    if not args.execute:
        need(args.run_dir.resolve() in ALLOWED,'Unknown actual run');print(json.dumps({'status':'CPU_default_dry_no_actions','run_dir':str(args.run_dir.resolve())}));return
    need(args.output is not None and args.output.resolve().parent==LAB/'reports' and
        args.output.name.startswith('summary_fidelity') and args.output.suffix=='.json','Create-only owned report path required')
    report=inspect(args.run_dir)
    with args.output.open('x') as handle:json.dump(report,handle,indent=2,sort_keys=True);handle.write('\n')
    print(json.dumps({'status':report['status'],'actual_compactions':report['actual_compactions'],
        'output':str(args.output),'sha256':digest(args.output.read_bytes())}))


if __name__=='__main__':main()
