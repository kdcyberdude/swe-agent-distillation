"""Process-safe native-agent trace attribution, preserving mixed-batch context."""
from collections import defaultdict
from bisect import bisect_right
import json
from pathlib import Path
import re
import sqlite3
from statistics import mean,median

from prepare_partition import HERE,save,sha
from analyze_cast_pipeline_cadence import union_ns


def classify(text):
    match=re.fullmatch(r'gemma31b_target_logits_M(\d+)_K5376',text)
    if match:return 'target_head_M'+match[1],None
    if text=='gemma31b_assistant_propose':return 'assistant_propose',None
    match=re.fullmatch(r'execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)',text)
    if match:
        prefills,prefill_tokens,requests,tokens=map(int,match.groups())
        if prefill_tokens:return 'target_forward',f'prefill{prefill_tokens}'
        if tokens:return 'target_forward',f'decode{requests}req_{tokens}queries'
        return 'empty_context','empty'
    return None


def analyze():
    proof=HERE/'value_columns_profile_closed_audit_v2.json';audit=json.loads(proof.read_text())
    assert audit['diagnostic_profile_capture_qualified']
    database=Path(audit['trace_files'][0]['path']);assert sha(database)==audit['trace_files'][0]['sha256']
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True) as c:
        strings=dict(c.execute('SELECT id,value FROM StringIds'));ranges=defaultdict(list)
        for a,b,tid,text,index in c.execute('SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS'):
            tag=classify(text or strings.get(index,''))
            if tag is not None and b is not None:ranges[tid].append((a,b,*tag))
        api=defaultdict(list)
        for a,b,tid,correlation in c.execute('SELECT start,end,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME'):
            api[tid//2**24,correlation].append((a,b,tid))
        kernels=c.execute('SELECT deviceId,start,end,globalPid,correlationId,demangledName,graphId,streamId FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchall()
    # Native sampling calls one proposal after each target head on the same
    # launch thread. Keep that association only within adjacent head ranges.
    for tid,items in ranges.items():
        heads=sorted(r for r in items if r[2].startswith('target_head_'))
        ends=[r[1] for r in heads]
        for index,(a,b,tag,work) in enumerate(items):
            if work is not None:continue
            contexts=[r for r in items if r[2] in ('target_forward','empty_context') and r[0]<=a and b<=r[1]]
            if contexts:work=min(contexts,key=lambda r:r[1]-r[0])[3]
            elif tag=='target_head_M10':work='decode2req_10queries'
            elif tag=='assistant_propose':
                i=bisect_right(ends,a)-1
                if i>=0 and (i+1==len(heads) or b<=heads[i+1][0]):
                    work='following_'+heads[i][2]
            items[index]=(a,b,tag,work or 'unassigned_context')
    priority=lambda tag:0 if tag.startswith('target_head_') else {'assistant_propose':1,'target_forward':2,'empty_context':3}[tag]
    calls=defaultdict(list);unknown=defaultdict(list);head_events=defaultdict(list)
    for gpu,a,b,pid,correlation,name,graph,stream in kernels:
        matches={(na,nb,tid,tag,work) for ra,rb,tid in api[pid//2**24,correlation]
            for na,nb,tag,work in ranges[tid] if na<=ra and rb<=nb}
        event=(a,b,strings[name],graph,stream)
        if matches:
            key=min(matches,key=lambda r:(priority(r[3]),r[1]-r[0]));na,nb,tid,tag,work=key
            calls[gpu,tag,work,na,nb,tid].append(event)
        else:unknown[gpu].append(event)
    grouped=defaultdict(list)
    for (gpu,tag,work,na,nb,tid),events in calls.items():
        grouped[gpu,tag,work].append(events)
        if tag.startswith('target_head_'):head_events[gpu].append((min(e[0] for e in events),tag,work))
    summaries=[];details={}
    for (gpu,tag,work),groups in sorted(grouped.items()):
        unions=[union_ns([(e[0],e[1]) for e in events])/1e6 for events in groups]
        spans=[(max(e[1] for e in events)-min(e[0] for e in events))/1e6 for events in groups]
        events=[e for group in groups for e in group];names=defaultdict(list)
        for a,b,name,graph,stream in events:names[name].append((b-a)/1e6)
        row=dict(gpu=gpu,scope=tag,workload=work,calls=len(groups),kernel_events=len(events),
            mean_kernel_union_ms=mean(unions),median_kernel_union_ms=median(unions),
            mean_device_span_ms=mean(spans),kernel_duration_sum_ms=sum(e[1]-e[0] for e in events)/1e6,
            graph_kernel_events=sum(bool(e[3]) for e in events))
        summaries.append(row);details[f'{gpu}:{tag}:{work}']=[dict(name=n,count=len(values),sum_ms=sum(values),mean_ms=mean(values))
            for n,values in sorted(names.items(),key=lambda kv:sum(kv[1]),reverse=True)]
    cadences={}
    for gpu,events in head_events.items():
        events.sort();gaps=[(b[0]-a[0])/1e6 for a,b in zip(events,events[1:])]
        cadences[str(gpu)]=dict(count=len(gaps),mean_ms=mean(gaps),median_ms=median(gaps),minimum_ms=min(gaps),maximum_ms=max(gaps)) if gaps else {}
    report=dict(diagnostic_trace_attribution=True,phase_costs=summaries,kernels_by_scope=details,
        target_head_cadence=cadences,unassigned_kernel_events={str(g):len(v) for g,v in unknown.items()},
        source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),proof,database)},
        scope='Serialized process/correlation runtime join, then containing launch-thread NVTX scope. Head/proposal scopes take priority over outer execution. Context association is explicit; missing contexts stay unknown or are associated only to the adjacent previous head on the same launch thread. Kernel unions/device spans include waits and launch gaps and are not standalone critical-path estimates. Head cadence includes prefill and decode. Captured assistant-head Python markers do not run on replay, so no separate assistant-head duration is invented. No profiled speed/MFU promotion.',
        performance_gain_qualified=False,sustained_50pct_qualified=False)
    save(HERE/'value_columns_profile_phase_analysis_v1.json',report)
    print(json.dumps(dict(phase_costs=summaries,target_head_cadence=cadences,GPU5_top_kernels={key:rows[:4] for key,rows in details.items() if key.startswith('5:')})))


if __name__=='__main__':analyze()
