"""Bound actual native HTTP prompt lengths during the retained CUDA capture."""
import json
from pathlib import Path
import sqlite3

from prepare_partition import HERE,save,sha


def analyze():
    proof=HERE/'value_columns_profile_closed_audit_v2.json';audit=json.loads(proof.read_text())
    assert audit['diagnostic_profile_capture_qualified']
    run=Path(audit['run']);database=Path(audit['trace_files'][0]['path'])
    assert sha(database)==audit['trace_files'][0]['sha256']
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True) as connection:
        epoch,origin=connection.execute('SELECT utcEpochNs,systemClockNs FROM TARGET_INFO_SESSION_START_TIME').fetchone()
        begin,end=connection.execute('SELECT min(start),max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchone()
    begin+=origin;end+=origin
    window_path=run/'performance/window.json';window=json.loads(window_path.read_text())
    offsets={key:(epoch-origin)-(window[key]['realtime_ns']-window[key]['monotonic_ns'])
        for key in ('start_clocks','cleanup_before')}
    assert all(abs(value)<100000 for value in offsets.values())
    paths=sorted(run.glob('**/provider_calls.jsonl'));assert paths
    calls={};finished={}
    for path in paths:
        for line in path.read_text().splitlines():
            row=json.loads(line);key=(str(path.relative_to(run)),row['call_id'])
            if row['type']=='start':
                assert key not in calls;calls[key]=row
            elif row['type']=='finish':
                assert key not in finished;finished[key]=row
    active=[]
    for key,row in calls.items():
        stop=finished.get(key)
        if row['model_started_ns']<end and (stop is None or stop['finished_ns']>=begin):
            active.append(dict(record=key[0],call_id=key[1],prompt_tokens=row['prompt_tokens'],
                model_started_ns=row['model_started_ns'],finished_ns=stop['finished_ns'] if stop else None,
                completed_usage=stop.get('usage') if stop else None))
    assert active and all(row['prompt_tokens']>0 for row in active)
    report=dict(clock_alignment_errors_ns=offsets,capture_monotonic_ns=[begin,end],
        capture_ms=(end-begin)/1e6,overlapping_native_HTTP_calls=active,
        overlapping_call_count=len(active),minimum_prompt_tokens=min(row['prompt_tokens'] for row in active),
        maximum_prompt_tokens=max(row['prompt_tokens'] for row in active),
        source_sha256={str(path):sha(path) for path in [Path(__file__).resolve(),proof,database,window_path]+paths},
        scope='Clock-validated native model-call intervals overlap the full captured device span. Prompt counts are native provider metadata; no prompt contents copied. Completed usage can extend beyond capture and does not establish instantaneous KV context or identify individual GPU request IDs. This startup/growing-history trace cannot qualify useful near32K, warmed latency, throughput or MFU.')
    save(HERE/'value_columns_profile_capture_context_v1.json',report)
    print(json.dumps({key:report[key] for key in ('clock_alignment_errors_ns','capture_ms','overlapping_call_count','minimum_prompt_tokens','maximum_prompt_tokens')}))


if __name__=='__main__':analyze()
