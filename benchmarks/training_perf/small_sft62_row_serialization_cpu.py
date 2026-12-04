"""Bounded CPU cost of the original growing row-array rewrite on retained actual data."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import statistics
import time


def full_rewrites(rows):
    current=[];total_bytes=0;last=None
    for row in rows:
        current.append(row)
        last=json.dumps({'rank':0,'rows':current},indent=2)+'\n'
        total_bytes+=len(last.encode())
    return last,total_bytes


def journal_and_final(rows):
    current=[];total_bytes=0;last=None
    for i,row in enumerate(rows):
        current.append(row)
        record=json.dumps(row,separators=(',',':'))+'\n'
        total_bytes+=len(record.encode())
        if i<=1 or i==len(rows)-1:
            last=json.dumps({'rank':0,'rows':current},indent=2)+'\n'
            total_bytes+=len(last.encode())
    return last,total_bytes


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--fixture',type=Path,required=True);a=p.parse_args()
    output=a.output;output.mkdir(parents=True,exist_ok=False)
    (output/'cost.json').write_text(json.dumps(dict(decision='Does repeated full-array JSON serialization have material CPU cost at the actual600run row count?',
        cheaper_evidence='Short32update interstep profile cannot establish the growth cost at162updates; retained exact fullcounter row records allow a CPU-only comparison.',
        CPU_threads=2,host_RAM_GiB=2,timeout_seconds=90,repeats=3,GPU_calls=0,model_binaries_written=0,
        scope='Serialization only, excludes filesystem IO and GPU training. Proposed streaming preserves every completed row andfinal exact full-array bytes; no performance/MFU qualification.'),indent=2)+'\n')
    raw=a.fixture.read_text();data=json.loads(raw);rows=data['rows']
    report=dict(passed=False,GPU_calls=0,fixture=str(a.fixture),fixture_sha256=hashlib.sha256(a.fixture.read_bytes()).hexdigest(),
        fixture_records=len(rows),fixture_bytes=len(raw.encode()),measurements=[],
        scope='CPU serialization only. Actual original rank0 row bytes/values, no generated training work andno useful MFU credit. File IO excluded. Neither old failed candidates nor a future journal are qualified by this result.')
    for size in (15,32,len(rows)):
        chosen=rows[:size];before=[];after=[];old_bytes=new_bytes=None
        for repeat in range(3):
            order=(('before',full_rewrites),('after',journal_and_final)) if repeat%2==0 else (('after',journal_and_final),('before',full_rewrites))
            outputs={}
            for name,function in order:
                start=time.perf_counter();final,encoded=function(chosen);seconds=time.perf_counter()-start
                (before if name=='before' else after).append(seconds)
                outputs[name]=final
                if name=='before':old_bytes=encoded
                else:new_bytes=encoded
            if outputs['before']!=outputs['after']:raise ValueError('Exact final original full-array serialization required')
            if size==len(rows) and outputs['before']!=raw:raise ValueError('Retained actual final bytes must be reproduced exactly')
        report['measurements'].append(dict(records=size,full_rewrite_seconds=before,journal_final_seconds=after,
            mean_full_rewrite_seconds=statistics.mean(before),mean_journal_final_seconds=statistics.mean(after),
            mean_saved_seconds_per_update=(statistics.mean(before)-statistics.mean(after))/max(1,size-1),
            full_rewrite_serialized_bytes=old_bytes,journal_final_serialized_bytes=new_bytes,final_full_array_byte_exact=True))
    report.update(passed=True,finished_utc=datetime.now(timezone.utc).isoformat())
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'records':len(rows),'full_size_saved_ms_per_update':1000*report['measurements'][-1]['mean_saved_seconds_per_update']}))
