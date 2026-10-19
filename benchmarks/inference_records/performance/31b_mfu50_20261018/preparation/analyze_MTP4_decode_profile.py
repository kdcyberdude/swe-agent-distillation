"""Attribute the closed MTP4 trace by process-safe API/NVTX containment."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import mean, median

from prepare_partition import HERE, save, sha
from analyze_cast_pipeline_cadence import union_ns


def analyze():
    proof = HERE/'MTP4_decode_profile_closed_audit_v1.json'
    audit = json.loads(proof.read_text())
    assert audit['diagnostic_profile_capture_qualified']
    database = Path(audit['trace_files'][0]['path'])
    assert sha(database) == audit['trace_files'][0]['sha256']
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True) as c:
        strings = dict(c.execute('SELECT id,value FROM StringIds'))
        ranges = defaultdict(list)
        for a,b,tid,text,si in c.execute('SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS'):
            text = text or strings.get(si,'')
            if text.startswith('gemma31b_target_logits_M5_'): tag = 'target_logits'
            elif text == 'gemma31b_assistant_propose': tag = 'assistant_propose'
            elif text == 'execute_context_0(0)_generation_1(5)': tag = 'target_forward'
            elif text == 'execute_context_0(0)_generation_0(0)': tag = 'empty_context'
            else: continue
            ranges[tid].append((a,b,tag))
        api = defaultdict(list)
        for a,b,tid,corr in c.execute('SELECT start,end,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME'):
            api[tid//2**24,corr].append((a,b,tid))
        kernels = c.execute('SELECT deviceId,start,end,globalPid,correlationId,demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchall()
    priority = {'target_logits':0,'assistant_propose':1,'target_forward':2,'empty_context':3}
    assigned, calls, all_kernels = defaultdict(list), defaultdict(list), defaultdict(list)
    for gpu,a,b,pid,corr,name in kernels:
        name = strings[name]
        all_kernels[gpu].append((a,b,name))
        matches = {(na,nb,tid,tag) for ra,rb,tid in api[pid//2**24,corr]
            for na,nb,tag in ranges[tid] if na <= ra and rb <= nb}
        if matches:
            selected = min(matches,key=lambda r:priority[r[3]])
            tag = selected[3]
            calls[gpu,tag,selected].append((a,b,name))
        else: tag = 'unassigned'
        assigned[gpu,tag].append((a,b,name))
    summaries = []
    details = {}
    for (gpu,tag),events in sorted(assigned.items()):
        durations = [union_ns([(a,b) for a,b,n in rows])/1e6 for (g,t,key),rows in calls.items() if (g,t)==(gpu,tag)]
        count = len(durations)
        by_name = defaultdict(list)
        for a,b,name in events: by_name[name].append((b-a)/1e6)
        largest = sorted(by_name,key=lambda n:sum(by_name[n]),reverse=True)
        summaries.append(dict(gpu=gpu,scope=tag,attributed_calls=count,kernel_count=len(events),
            kernel_duration_sum_ms=sum(b-a for a,b,n in events)/1e6,
            kernel_interval_union_ms=union_ns([(a,b) for a,b,n in events])/1e6,
            mean_kernel_union_ms_per_call=mean(durations) if count else None,
            median_kernel_union_ms_per_call=median(durations) if count else None))
        details[f'{gpu}:{tag}'] = [dict(name=n,count=len(by_name[n]),sum_ms=sum(by_name[n]),mean_ms=mean(by_name[n])) for n in largest]
    begin,end = min(k[1] for k in kernels),max(k[2] for k in kernels)
    head_calls = sorted((min(a for a,b,n in rows),max(b for a,b,n in rows))
        for (gpu,tag,key),rows in calls.items() if gpu==5 and tag=='target_logits')
    spacings = [(b[0]-a[0])/1e6 for a,b in zip(head_calls,head_calls[1:])]
    report = dict(diagnostic_trace_attribution=True,capture_ms=(end-begin)/1e6,
        phase_costs=summaries,kernels_by_scope=details,
        target_head_start_spacing_ms=dict(count=len(spacings),mean=mean(spacings),median=median(spacings)) if spacings else None,
        capture_context_labels=audit['NVTX_labels'],
        mapping='Serialized process identity+correlation ID runtime join, then containing launch-thread NVTX range. Target-logits/proposal scopes take priority over enclosing contexts. CUDA graph nodes retain their runtime launch join.',
        scope='Diagnostic profiled kernel sums/unions, not an unprofiled speedup or whole-model critical path. Proposal scope includes captured assistant graphs; its head marker is not executed on replay, so no assistant-head duration is invented. Empty-context labels can include required feedback/sampling work and do not prove idle time. Unknown kernels remain unassigned. Accepted useful-work MFU is not inferred from five verification queries or draft work.',
        full_quality_qualified=False,sustained_MFU_qualified=False,performance_gain_qualified=False,
        source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),proof,database)})
    save(HERE/'MTP4_decode_profile_phase_analysis_v1.json',report)
    print(json.dumps(dict(capture_ms=report['capture_ms'],phase_costs=summaries,
        target_head_start_spacing_ms=report['target_head_start_spacing_ms'],GPU5_top_kernels={tag:details.get('5:'+tag,[])[:4] for tag in ('target_logits','assistant_propose','empty_context','unassigned')})))


if __name__ == '__main__':
    analyze()
