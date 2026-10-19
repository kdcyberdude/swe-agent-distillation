"""Align complete target passes across PP ranks using their actual query sequence."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import mean,median

from prepare_partition import HERE,sha,save
from analyze_value_columns_profile import classify
from analyze_cast_pipeline_cadence import union_ns


def analyze():
    proof=HERE/'value_columns_profile_closed_audit_v2.json';audit=json.loads(proof.read_text())
    assert audit['diagnostic_profile_capture_qualified']
    database=Path(audit['trace_files'][0]['path']);assert sha(database)==audit['trace_files'][0]['sha256']
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True) as connection:
        strings=dict(connection.execute('SELECT id,value FROM StringIds'));ranges=defaultdict(list)
        for a,b,tid,text,index in connection.execute('SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS'):
            label=text or strings.get(index,'');tag=classify(label)
            if tag is not None and b is not None:ranges[tid].append((a,b,*tag))
        api=defaultdict(list)
        for a,b,tid,corr in connection.execute('SELECT start,end,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME'):
            api[tid//2**24,corr].append((a,b,tid))
        kernels=connection.execute('SELECT deviceId,start,end,globalPid,correlationId,demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchall()
    grouped=defaultdict(list)
    for gpu,a,b,pid,corr,name in kernels:
        matches={(na,nb,tid,tag,work) for ra,rb,tid in api[pid//2**24,corr]
            for na,nb,tag,work in ranges[tid] if na<=ra and rb<=nb}
        if not matches:continue
        key=min(matches,key=lambda row:(0 if row[3].startswith('target_head_') else
            1 if row[3]=='assistant_propose' else 2,row[1]-row[0]))
        na,nb,tid,tag,work=key
        grouped[gpu,tid,na,nb,tag,work].append((a,b,strings[name]))
    layers=[12,12,8,9,7,12];passes=defaultdict(list);heads=defaultdict(list);proposals=defaultdict(list)
    for (gpu,tid,na,nb,tag,work),events in grouped.items():
        if tag=='target_forward':
            marlin=sum(name.startswith('void marlin::Marlin<') for a,b,name in events)
            complete=marlin==4*layers[gpu]
            passes[gpu].append(dict(tid=tid,host_begin=na,host_end=nb,work=work,complete=complete,
                marlin_calls=marlin,device_begin=min(a for a,b,name in events),device_end=max(b for a,b,name in events),
                kernel_union_ns=union_ns([(a,b) for a,b,name in events]),kernel_events=len(events)))
        elif tag.startswith('target_head_'):heads[gpu,tid].append((na,nb,events))
        elif tag=='assistant_propose':proposals[gpu,tid].append((na,nb,events))
    for gpu in passes:passes[gpu].sort(key=lambda row:row['host_begin'])
    sequences={gpu:[row for row in passes[gpu] if row['complete']] for gpu in range(6)}
    assert all(len(rows)>=20 for rows in sequences.values()),'Insufficient complete native target passes'
    offsets={0:0};alignments={}
    anchor=sequences[0]
    for gpu in range(1,6):
        rows=sequences[gpu];candidates=[]
        for offset in range(-8,9):
            pairs=[(i,i+offset) for i in range(len(anchor)) if 0<=i+offset<len(rows)]
            if len(pairs)<min(len(anchor),len(rows))-6:continue
            if all(anchor[i]['work']==rows[j]['work'] for i,j in pairs):candidates.append((len(pairs),offset))
        assert candidates,('No matching native query sequence',gpu)
        maximum=max(n for n,offset in candidates);best=[offset for n,offset in candidates if n==maximum]
        assert len(best)==1,('Ambiguous PP sequence alignment',gpu,candidates)
        offsets[gpu]=best[0];alignments[str(gpu)]=dict(offset_from_rank0=best[0],matching_complete_passes=maximum)
    # Head and proposal are subsequent calls on the same launch thread. Bound
    # each association by the next target-forward scope, never by GPU overlap.
    for row in sequences[5]:
        following=[item for item in passes[5] if item['host_begin']>row['host_begin']]
        stop=min((item['host_begin'] for item in following),default=float('inf'))
        selected_heads=[item for item in heads[5,row['tid']] if row['host_end']<=item[0] and item[1]<=stop]
        selected_proposals=[item for item in proposals[5,row['tid']] if row['host_end']<=item[0] and item[1]<=stop]
        if len(selected_heads)==len(selected_proposals)==1:
            ha,hb,he=selected_heads[0];pa,pb,pe=selected_proposals[0]
            assert hb<=pa
            row.update(head_kernel_union_ns=union_ns([(a,b) for a,b,name in he]),
                proposal_kernel_union_ns=union_ns([(a,b) for a,b,name in pe]),proposal_kernel_events=len(pe),
                proposal_device_end=max(b for a,b,name in pe))
    aligned=[]
    for i,left in enumerate(anchor):
        indices={gpu:i+offsets[gpu] for gpu in range(6)}
        if not all(0<=j<len(sequences[gpu]) for gpu,j in indices.items()):continue
        rows=[sequences[gpu][indices[gpu]] for gpu in range(6)]
        assert all(row['work']==left['work'] for row in rows)
        if 'proposal_device_end' not in rows[5]:continue
        aligned.append(dict(rank0_pass=i,work=left['work'],stage_kernel_union_ms=[r['kernel_union_ns']/1e6 for r in rows],
            target_head_kernel_union_ms=rows[5]['head_kernel_union_ns']/1e6,
            assistant_proposal_kernel_union_ms=rows[5]['proposal_kernel_union_ns']/1e6,
            proposal_kernel_events=rows[5]['proposal_kernel_events'],
            rank0_begin_ns=rows[0]['device_begin'],last_proposal_end_ns=rows[5]['proposal_device_end'],
            whole_pipeline_span_ms=(rows[5]['proposal_device_end']-rows[0]['device_begin'])/1e6))
    assert aligned
    summaries={}
    for work in sorted({row['work'] for row in aligned}):
        rows=[row for row in aligned if row['work']==work]
        summaries[work]=dict(complete_aligned_passes=len(rows),
            median_stage_kernel_union_ms=[median(row['stage_kernel_union_ms'][gpu] for row in rows) for gpu in range(6)],
            median_target_head_kernel_union_ms=median(row['target_head_kernel_union_ms'] for row in rows),
            median_assistant_proposal_kernel_union_ms=median(row['assistant_proposal_kernel_union_ms'] for row in rows),
            median_whole_pipeline_span_ms=median(row['whole_pipeline_span_ms'] for row in rows),
            proposal_kernel_event_counts=dict(Counter(row['proposal_kernel_events'] for row in rows)))
    report=dict(existing_trace_only=True,new_GPU_jobs=0,sequence_alignment=alignments,
        complete_passes_per_rank={str(gpu):len(rows) for gpu,rows in sequences.items()},
        incomplete_passes_per_rank={str(gpu):sum(not row['complete'] for row in rows) for gpu,rows in passes.items()},
        summaries=summaries,aligned_passes=aligned,
        source_sha256={str(path):sha(path) for path in (Path(__file__).resolve(),proof,database)},
        scope='Process/correlation runtime join and native launch-thread scopes. A complete target pass requires four Marlin projections per actual layer. Ordered query signatures uniquely align overlapping PP passes; head/proposal calls must fit after that target scope and before the next target scope on its thread. Kernel unions and whole pipeline spans are observations, not isolated latency or critical-path causality. Edges remain incomplete and proposal kernel counts are retained. Old cold/growing-history policy profile only; no new-policy speed/MFU/quality qualification.')
    save(HERE/'value_columns_pipeline_cadence_CPU_v1.json',report)
    print(json.dumps(dict(alignment=alignments,summaries=summaries)))


if __name__=='__main__':analyze()
