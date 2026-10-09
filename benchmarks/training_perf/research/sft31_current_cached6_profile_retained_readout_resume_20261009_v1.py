"""One-pass recovery of the failed cached6 profile; no framework or tensor reads."""
import codecs
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_cached6_update6_profile_resume_20261009_v1'
ART=JOB/'worker/candidate'
STEM='sft31-current-cached6-profile-retained-resume-20261009-'
AP=HERE/'sft31-current-cached6-profile-resume-20261009-admitted-plan-v1.json'

def require(v,msg):
    if not v:raise ValueError(msg)

def read(p):return json.loads(Path(p).read_text())

def pin(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),sha256=h.hexdigest(),bytes=p.stat().st_size)

def write(p,value):
    with p.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')

class Trace:
    """Decode with a cursor, never repeatedly copy the remaining 1MiB per event."""
    def __init__(self,path):self.path=path;self.meta=None;self.sha256=None
    def __iter__(self):
        decoder=json.JSONDecoder();utf=codecs.getincrementaldecoder('utf-8')();digest=hashlib.sha256();space=re.compile(r'\s*')
        with self.path.open('rb') as f:
            def chunk():
                b=f.read(1<<20);digest.update(b);return utf.decode(b,final=not b)
            buffer=chunk();match=re.search(r'"traceEvents"\s*:\s*\[',buffer)
            require(match,'Trace header array within first1MiB');header=buffer[:match.end()-1];pos=match.end()
            while True:
                pos=space.match(buffer,pos).end()
                if pos==len(buffer):buffer=chunk();pos=0;require(buffer,'Truncated array');continue
                if buffer[pos]==',':pos+=1;continue
                if buffer[pos]==']':
                    tail=buffer[pos+1:]
                    while True:
                        more=chunk()
                        if not more:break
                        tail+=more;require(len(tail)<1<<20,'Bounded trace footer')
                    self.meta=json.loads(header+'[]'+tail);self.sha256=digest.hexdigest();return
                try:event,end=decoder.raw_decode(buffer,pos)
                except json.JSONDecodeError:
                    buffer=buffer[pos:]+chunk();pos=0;require(len(buffer)<16<<20,'Bounded incomplete event');continue
                require(isinstance(event,dict),'Object event');pos=end;yield event

def merged(spans):
    result=[]
    for a,b in sorted(spans):
        if a>=b:continue
        if result and a<=result[-1][1]:result[-1]=(result[-1][0],max(b,result[-1][1]))
        else:result.append((a,b))
    return result

def length(spans):return sum(b-a for a,b in merged(spans))/1e6

def overlap(left,right):
    a,b=merged(left),merged(right);i=j=0;total=0.
    while i<len(a) and j<len(b):
        total+=max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1]<b[j][1]:i+=1
        else:j+=1
    return total/1e6

def recover(rank):
    path=ART/f'rank{rank}.trace.json';require(path.stat().st_size<=512*2**20,'Original per-rank trace cap');trace=Trace(path);counts=Counter();annotations=[];gpu=[];runtime={};waits=[];flows=Counter();copybytes=Counter();metadata=[]
    pid=read(ART/f'rank{rank}.boot.json')['pid'];labels={};runtime_duplicates=0;raw_count=0
    for e in trace:
        raw_count+=1;require(raw_count<=2000000,'Bounded raw events');cat=e.get('cat','');counts[cat]+=1
        if e.get('ph')=='M' and e.get('name') in ('process_name','thread_name'):metadata.append(e)
        if cat=='fwdbwd':flows[e.get('ph','')]+=1
        if e.get('ph')!='X' or cat not in ('user_annotation','kernel','gpu_memcpy','gpu_memset','cuda_runtime','cuda_driver'):continue
        a,b=e['ts'],e['ts']+e['dur'];require(math.isfinite(a) and math.isfinite(b) and b>=a,'Finite event interval');name=e['name'];args=e.get('args',{})
        if cat=='user_annotation':
            require(e['pid']==pid,'Actual rank host PID')
            annotations.append((a,b,name,e['tid']))
            if name.startswith('SFT31/critical/'):
                match=re.fullmatch(r'SFT31/critical/rank(\d+)/update(\d+)/(forward|backward)/call(\d+)/(.*)/([^/]+)',name)
                require(match and int(match[1])==rank and int(match[2])==6,'Current complete update annotation')
                ordinal=int(match[4]);require(ordinal not in labels,'Unique source label ordinal');labels[ordinal]=dict(label=name,phase=match[3],module_name=match[5],module_class=match[6])
        elif cat in ('cuda_runtime','cuda_driver'):
            require(e['pid']==pid,'Actual CUDA launch PID')
            if 'Synchronize' in name:waits.append((a,b))
            corr=args.get('correlation')
            if corr is not None:
                value=(a,b,name,e['tid'],args.get('External id'))
                if corr in runtime:runtime[corr]=None;runtime_duplicates+=1
                else:runtime[corr]=value
        else:
            kind='nccl' if cat=='kernel' and 'nccl' in name.lower() else 'compute' if cat=='kernel' else 'copy_memset'
            gpu.append((a,b,name,kind,args.get('correlation'),args.get('External id'),args.get('device')))
            if kind=='copy_memset':
                n=args.get('bytes');copybytes['known_bytes' if type(n) is int and n>=0 else 'unknown_events']+=n if type(n) is int and n>=0 else 1
    full=[e for e in annotations if e[2]=='SFT31/complete_update'];require(len(full)==1,'One complete update region');a,b=full[0][:2]
    require(labels and sorted(labels)==list(range(len(labels))),'Contiguous recovered call labels')
    def clip(items):return [(max(a,x),min(b,y)) for x,y in items if max(a,x)<min(b,y)]
    compute=clip([(x,y) for x,y,_,k,*_ in gpu if k=='compute']);nccl=clip([(x,y) for x,y,_,k,*_ in gpu if k=='nccl']);copies=clip([(x,y) for x,y,_,k,*_ in gpu if k=='copy_memset'])
    busy=merged(compute+nccl+copies);idle=[];cursor=a
    for x,y in busy:
        if cursor<x:idle.append((cursor,x))
        cursor=max(cursor,y)
    if cursor<b:idle.append((cursor,b))
    groups=defaultdict(list);bythread=defaultdict(list)
    for x,y,name,tid in annotations:
        bythread[tid].append((x,y,name))
        if name.startswith('SFT31/critical/'):
            c=name.rsplit('/',1)[1];groups[c].append((x,y))
        elif name.startswith(('SFT/','SFT31/','FSDP::')):groups[name].append((x,y))
    group_metrics={name:dict(CPU_union_seconds=length(clip(v)),GPU_idle_overlap_seconds=overlap(clip(v),idle),GPU_compute_overlap_seconds=overlap(clip(v),compute),NCCL_overlap_seconds=overlap(clip(v),nccl),count=len(v)) for name,v in groups.items()}
    # Exact unique CUDA launch correlation and enclosing same-host-thread source annotation.
    launch_scopes={};direct=Counter();unassigned=Counter();kernel_names=Counter()
    launches=defaultdict(list)
    for corr,r in runtime.items():
        if r is not None:launches[r[3]].append((r[0],r[1],corr))
    for tid,items in launches.items():
        parents=sorted(v for v in bythread[tid] if v[2].startswith('SFT31/critical/'));cursor=0;active=[]
        for x,y,corr in sorted(items):
            while cursor<len(parents) and parents[cursor][0]<=x:active.append(parents[cursor]);cursor+=1
            active=[v for v in active if v[1]>=x];candidates=[v for v in active if v[1]>=y]
            if candidates:
                minimum=min(v[1]-v[0] for v in candidates);nearest=[v for v in candidates if v[1]-v[0]==minimum]
                if len(nearest)==1:launch_scopes[corr]=nearest[0][2]
    direct_spans=defaultdict(list);prefetch_nccl=[]
    for x,y,name,k,corr,external,device in gpu:
        kernel_names[name]+=max(0,min(b,y)-max(a,x))/1e6
        r=runtime.get(corr)
        if r is None:unassigned['missing_or_ambiguous_launch']+=1;continue
        direct['unique_runtime_correlation_events']+=1
        if corr in launch_scopes:
            cls=launch_scopes[corr].rsplit('/',1)[1];direct_spans[cls].append((x,y));direct['direct_source_annotation_events']+=1
            if k=='nccl' and '/_backward_prefetch/' in launch_scopes[corr]:prefetch_nccl.append((x,y))
        else:unassigned['no_enclosing_direct_source_annotation']+=1
    direct_metrics={name:dict(GPU_union_seconds=length(clip(v)),GPU_event_count=len(v)) for name,v in direct_spans.items()}
    header=trace.meta;metadata_fields={k:v for k,v in header.items() if k not in ('traceEvents','deviceProperties')}
    seconds=(b-a)/1e6
    return dict(rank=rank,status='RETAINED_COMPLETE_UPDATE_DIAGNOSTIC_RECOVERED_PARTIAL_METADATA',trace=dict(path=str(path),sha256=trace.sha256,bytes=path.stat().st_size),host_PID=pid,raw_event_counts=dict(counts),flow_endpoint_counts=dict(flows),trace_header=metadata_fields,process_thread_metadata=metadata,complete_update=dict(start_trace_us=a,end_trace_us=b,seconds=seconds),GPU_compute_union_seconds=length(compute),GPU_NCCL_union_seconds=length(nccl),GPU_copy_memset_union_seconds=length(copies),GPU_busy_union_seconds=length(busy),GPU_idle_union_seconds=length(idle),source_group_metrics=group_metrics,direct_launch_source_metrics=direct_metrics,correlation_counts=dict(direct),correlation_unknown_counts=dict(unassigned),duplicate_runtime_correlations=runtime_duplicates,source_label_count=len(labels),source_label_examples=[labels[i] for i in sorted(labels)[:3]],copy_bytes=dict(copybytes),top_executed_kernel_sums_seconds=kernel_names.most_common(12),genuine_prefetch_observation=dict(source_bound_NCCL_union_seconds=length(clip(prefetch_nccl)),overlap_with_non_NCCL_compute_seconds=overlap(clip(prefetch_nccl),compute)),limits=['Raw source labels recover class/name/phase/ordinal only; tensor metadata, per-call properties and FSDP module FQN are unknown.','Direct source binding uses unique CUDA runtime correlation and same-thread containment; autograd flow ownership and indirect callbacks are not qualified.','Overlap describes observed concurrency, not removable time or a predicted speedup. GPU idle is no tracked kernel/copy in this trace, not board telemetry.','Executed NCCL/copy intervals are not PCIe wire or DRAM utilization. Kernel sums may overlap; interval unions are the wall-clock scopes.','Bracketing realtime/monotonic anchors were lost; trace timestamps alone do not qualify cross-rank clock uncertainty.'])

def main():
    require(sorted(os.sched_getaffinity(0))==[44],'CPU44 only');require(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'Math1')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU180s')));signal.alarm(180);began=time.monotonic()
    plan=read(AP);outer=read(JOB/'receipt.json');child=read(ART/'receipt.json');launch=read(JOB/'launch.json');job=read(JOB/'job.json');log=(ART/'launcher.log').read_text()
    require(outer['exit_code']==child['exit_code']==1 and not outer['timed_out'],'Original failed run');require('NameError: name \'json\' is not defined' in log,'Original first local exporter failure')
    require(job['source_sha256']==launch['source_sha256'] and child['plan_SHA256']==pin(AP)['sha256'],'Original actual source/plan closure')
    require(read(JOB/'worker/executed-plan.json')==plan,'Same executed current plan')
    rows=[];evidence=[pin(AP),pin(JOB/'receipt.json'),pin(ART/'receipt.json'),pin(JOB/'launch.json'),pin(JOB/'job.json'),pin(ART/'launcher.log')]
    for rank in range(6):
        boot=read(ART/f'rank{rank}.boot.json');startup=read(ART/f'lease-startup-rank{rank}.json');cache=read(ART/f'packed-retention-rank{rank}.json');init=read(ART/f'row-only-initializer-rank{rank}.json');data=read(ART/f'rank{rank}.json')
        require(startup['rank_PID']==boot['pid'] and startup['plan_sha256']==cache['plan_sha256']==child['plan_SHA256'] and startup['entry_sha256']==cache['entry_sha256']==plan['source_sha256'][str(HERE/'sft31_current_cached6_profile_resume_20261009_v1.py')],'Rank startup/current source joins')
        require(startup['queue_ancestor_lease_witness']==cache['queue_ancestor_lease_witness'] and startup['queue_ancestor_lease_witness']['source_closure_exact'] and startup['queue_ancestor_lease_witness']['conflict_probes_blocked']==7,'Original seven exclusive ancestor lease witness')
        require(init['initializer_only'] and init['earned_full_state_proof']['all_six_state_and_aliases_exact'] and not cache['completed'] and cache['original_native_methods_restored'],'Original row-only init and failure cache lifecycle')
        require([r['repetition'] for r in data['rows']]==list(range(6)) and all(not r['profiled'] for r in data['rows']),'Warmup and updates1–5 only retained')
        require(not (ART/f'rank{rank}.critical-modules.json').exists(),'Companion truly absent')
        rows.append(dict(rank=rank,retained_repetitions=[r['repetition'] for r in data['rows']],unprofiled_rows=data['rows'],final_cache=cache['original_native_final_cache'],failed_runtime=cache))
        evidence.extend(pin(ART/f) for f in (f'rank{rank}.boot.json',f'lease-startup-rank{rank}.json',f'packed-retention-rank{rank}.json',f'row-only-initializer-rank{rank}.json',f'rank{rank}.json'))
    result=dict(schema='sft31_current_cached6_retained_failed_profile_recovery_v1',refreshed_utc=datetime.now(timezone.utc).isoformat(),status='FAILED_OBSERVER_EXPORT_WITH_RECOVERABLE_ALL_SIX_COMPLETE_UPDATE_TRACES',job=str(JOB),source_lease_initializer_cache_joins=True,failure=dict(first_observed_local_rank=4,all_six_same_local_NameError=True,exception='NameError: json undefined in compiled exporter namespace',outer_receipt=outer,child_receipt=child),qualification=dict(performance=False,numerical=False,pilot_training_quality=False,broader_quality=False,physics_limit=False),unrecoverable=['Six scalar companion module_calls/properties/input shapes,strides,dtypes,devices,grad_enabled,FSDP module FQN/training state','Bracketing realtime/monotonic clock anchors and measured trace-write durations','Update6 persisted row: loss/gradient SHA/norm/optimizer counter/board phase energy/cache row/started-ended UTC/useful FLOPs','Final Adam/adapters training-state exports and aggregate worker/controller result; completed six-update trajectory qualification'],retained_rows=rows,evidence=evidence,ranks=[])
    for rank in range(6):
        row=recover(rank);write(HERE/(STEM+f'rank{rank}-result-v1.json'),row);result['ranks'].append(row);print(json.dumps(dict(rank=rank,seconds=row['complete_update']['seconds'],GPU_idle=row['GPU_idle_union_seconds'],elapsed=time.monotonic()-began)),flush=True)
    result['CPU_resources']=dict(affinity=[44],math_threads=1,AS_limit_bytes=2**30,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_GPU_model_archive_calls=0)
    result['reader_source']=pin(__file__);write(HERE/(STEM+'result-v1.json'),result);signal.alarm(0)

if __name__=='__main__':main()
