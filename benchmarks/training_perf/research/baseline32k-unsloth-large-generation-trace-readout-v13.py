"""Closed-only bounded-memory Chrome trace analysis; no model or DSO payload reads."""
import argparse
from collections import Counter,defaultdict
import datetime
import hashlib
import json
import math
from pathlib import Path
import resource
import statistics
import time

H=Path(__file__).resolve().parent;B=H.parents[1]/'results/training_perf'
LABEL='baseline32k-unsloth-large-GRPO32K-sharded-v13'
TRACE=B/LABEL/'generation-first-training.trace.json'
OUT=H/'baseline32k-unsloth-large-generation-trace-readout-v13.json'

def ref(path):
    before=path.stat();digest=hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda:file.read(2**20),b''):digest.update(chunk)
    after=path.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    return dict(path=str(path),bytes=after.st_size,sha256=digest.hexdigest())

def trace_events(path,header):
    decoder=json.JSONDecoder()
    with path.open('r') as stream:
        buffer=stream.read(65536);key=buffer.index('"traceEvents"');opening=buffer.index('[',key)
        header.update(json.loads(buffer[:key].rstrip().rstrip(',')+'}'))
        buffer=buffer[opening+1:];offset=0;ended=False
        while True:
            while offset<len(buffer) and buffer[offset] in ' \r\n\t,':offset+=1
            if offset<len(buffer) and buffer[offset]==']':ended=True;break
            try:value,end=decoder.raw_decode(buffer,offset)
            except json.JSONDecodeError:
                buffer=buffer[offset:];offset=0;assert len(buffer)<=4*2**20,'One event exceeds bounded4MiB record'
                chunk=stream.read(2**20);assert chunk,'Incomplete trace JSON array';buffer+=chunk;continue
            assert isinstance(value,dict);offset=end;yield value
            if offset>2**20:buffer=buffer[offset:];offset=0
        assert ended

def merge(intervals):
    result=[]
    for start,end in sorted(intervals):
        if result and start<=result[-1][1]:result[-1][1]=max(end,result[-1][1])
        else:result.append([start,end])
    return result

def summarize(values):
    if not values:return dict(count=0)
    ordered=sorted(values)
    return dict(count=len(values),median=statistics.median(values),p95=ordered[min(len(ordered)-1,math.ceil(.95*len(ordered))-1)],maximum=max(values))

def main():
    began=time.monotonic();assert not OUT.exists()
    resource.setrlimit(resource.RLIMIT_AS,(1800*2**20,1800*2**20))
    J=B/'gpu_queue/jobs'/LABEL;q=json.loads((J/'receipt.json').read_text());parent=json.loads((J/'worker/controller.json').read_text());worker=json.loads((B/LABEL/'reference.json').read_text())
    assert q['reason']=='completed' and not q['timed_out'] and worker['closed'] and parent['owned_consumer_removed']
    assert parent['reference_receipt_sha256']==ref(B/LABEL/'reference.json')['sha256']
    evidence=ref(TRACE);header={};categories=Counter();names=defaultdict(lambda:[0,0.]);runtime={};gpu=[];transfers=defaultdict(lambda:[0,0.,0,0]);examples={};xmin=None;xmax=None;events=0
    for row in trace_events(TRACE,header):
        events+=1;cat=row.get('cat','');categories[cat]+=1
        if row.get('ph')!='X':continue
        ts,dur=row.get('ts'),row.get('dur')
        if not isinstance(ts,(int,float)) or not isinstance(dur,(int,float)) or not math.isfinite(ts+dur) or dur<0:continue
        xmin=ts if xmin is None else min(xmin,ts);xmax=ts+dur if xmax is None else max(xmax,ts+dur)
        name=row.get('name','');key=(cat,name);assert len(names)<32768 or key in names,'Boundedname table';names[key][0]+=1;names[key][1]+=dur
        args=row.get('args',{});corr=args.get('correlation')
        if cat in ('cuda_runtime','cuda_driver') and isinstance(corr,int):
            assert len(runtime)<524288 or corr in runtime,'Boundedruntime correlation table'
            runtime[corr]=(ts,ts+dur,name)
        if cat in ('kernel','gpu_memcpy','gpu_memset'):
            device=args.get('device',row.get('pid'));stream=args.get('stream',row.get('tid'))
            assert isinstance(device,int) and device in (0,1,2) and len(gpu)<262144
            gpu.append((ts,ts+dur,device,stream,cat,name,corr))
            if cat!='kernel':
                values=transfers[name];values[0]+=1;values[1]+=dur
                b=args.get('bytes')
                if isinstance(b,(int,float)) and b>=0:values[2]+=b;values[3]+=1
                examples.setdefault(name,dict(cat=cat,pid=row.get('pid'),tid=row.get('tid'),args=args))
        assert time.monotonic()-began<240,'CPUstreaminganalysis bound'
    assert xmin is not None and xmax>xmin
    physical={0:0,1:1,2:5};per=[];merged_all=[];kernel_all=[];gaps=[];kernel_mix=defaultdict(lambda:[0,0.]);perstream=defaultdict(list);launch_delays=[]
    for start,end,dev,stream,cat,name,corr in gpu:
        if cat=='kernel':kernel_mix[name][0]+=1;kernel_mix[name][1]+=end-start
        perstream[(dev,stream)].append((start,end))
        if corr in runtime and runtime[corr][2].startswith(('cudaLaunch','cuLaunch')):launch_delays.append(start-runtime[corr][1])
    for dev in range(3):
        intervals=merge([(a,b) for a,b,d,*rest in gpu if d==dev]);kernels=merge([(a,b) for a,b,d,s,c,n,r in gpu if d==dev and c=='kernel'])
        merged_all.extend(intervals);kernel_all.extend(kernels)
        internal=[right[0]-left[1] for left,right in zip(intervals,intervals[1:])];gaps.extend(internal)
        per.append(dict(visible_ordinal=dev,physical_GPU=physical[dev],event_count=sum(d==dev for a,b,d,*rest in gpu),
            GPU_activity_union_us=sum(b-a for a,b in intervals),GPU_kernel_union_us=sum(b-a for a,b in kernels),
            first_activity_us=intervals[0][0] if intervals else None,last_activity_us=intervals[-1][1] if intervals else None,
            internal_gap_us=summarize(internal),scope='Union of recordeddevicekernel/memcpy/memset intervals in profilertrace; not SMoccupancy/MFU/DRAMutilization.'))
    all_union=merge(merged_all);changes=[]
    for a,b in merged_all:changes.extend([(a,1),(b,-1)])
    current=0;previous=xmin;bins=[0.]*4
    for when,delta in sorted(changes):
        if when>previous:bins[current]+=when-previous
        current+=delta;previous=when
    bins[current]+=max(0,xmax-previous)
    cuda_api=[dict(name=name,count=n,total_duration_us=dur) for (cat,name),(n,dur) in names.items() if cat in ('cuda_runtime','cuda_driver')]
    cuda_api.sort(key=lambda row:row['total_duration_us'],reverse=True)
    topcpu=[dict(category=cat,name=name,count=n,nested_sum_duration_us=dur) for (cat,name),(n,dur) in names.items() if cat not in ('kernel','gpu_memcpy','gpu_memset','cuda_runtime','cuda_driver')]
    topcpu.sort(key=lambda row:row['nested_sum_duration_us'],reverse=True)
    topkernel=[dict(name=name,count=n,summed_GPU_duration_us=dur) for name,(n,dur) in kernel_mix.items()];topkernel.sort(key=lambda row:row['summed_GPU_duration_us'],reverse=True)
    profile=worker['generation_profile'];qs={}
    for phase,snapshot in profile.get('quant_state_snapshots',{}).items():
        hist=Counter(tuple(row.get(k) for k in ('module_training','quant_state_training','layout','bits','dtype','fast_cache_is_None')) for row in snapshot['modules'])
        qs[phase]=dict(module_count=snapshot['module_count'],grad_enabled=snapshot['grad_enabled'],states=[dict(state=list(key),count=count) for key,count in hist.items()])
    record=dict(schema='baseline32k_unsloth_large_generation_closed_trace_readout_v13',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),passed_CPU_readout=True,
        evidence=[evidence,ref(B/LABEL/'reference.json'),ref(J/'receipt.json'),ref(J/'worker/controller.json'),ref(Path(__file__).resolve())],
        actual_outcome=dict(queue_exit_code=q['exit_code'],worker_passed=worker['passed'],error=worker.get('error'),actual_global_step=worker.get('actual_global_step'),verified_genuine_updates=worker['verified_genuine_GRPO_updates'],
            capture_acceptance_passed=evidence['bytes']<=16*2**20,trace_preserved=True,completed_observed_text_calls=len(profile['calls']),helper_restored=profile['restored'],inner_restored=profile['inner_forward_restored']),
        trace_header={key:header.get(key) for key in ('deviceProperties','cuda_driver_version','cuda_runtime_version','cupti_version','displayTimeUnit','baseTimeNanoseconds')},
        coordinate_scope='Chrome ts/dur conventionmicroseconds, same profilertracecoordinate only; no calibratedCLOCK_MONOTONIC/counterjoin or whole600 extension. Coldprefill/JIT andprofiler overhead included.',
        total_events=events,category_counts=dict(categories),trace_X_event_span_us=xmax-xmin,
        per_GPU=per,any_recorded_GPU_activity_union_us=sum(b-a for a,b in all_union),
        recorded_active_GPU_concurrency_us={str(n):value for n,value in enumerate(bins)},
        concurrency_scope='Exactunion of recordedperdevice intervals, zerobins only absenceofrecordedactivity. Profiler completeness/graphcoverage notindependentlyqualified; no hardwareidle proof.',
        GPU_kernel_mix=topkernel[:32],CUDA_API_calls_by_nested_duration=cuda_api[:24],CPU_events_by_nested_duration=topcpu[:24],
        nested_interval_scope='CPU andruntime summed durations overlap/nest; never addthem to derive wholejobtime or subtractfromGPUgaps.',
        GPUstream_gap_distribution=[dict(visible_ordinal=d,physical_GPU=physical[d],stream=s,gap_us=summarize([r[0]-l[1] for l,r in zip(merge(v),merge(v)[1:])])) for (d,s),v in perstream.items()],
        GPUstart_minus_correlated_CPU_launch_end_us=summarize(launch_delays),correlation_scope='Signedobserved scheduling span, not CPUwait/idle attribution. Negativevalues canoccur for asynchronousAPI/GPU overlap; unjoinedlaunchesunknown.',
        transfer_events=[dict(name=name,count=v[0],summed_GPU_duration_us=v[1],trace_reported_payload_bytes=v[2] if v[3] else None,events_with_bytes=v[3],example=examples[name]) for name,v in transfers.items()],
        transfer_scope='TraceCUDAcopy events/payloadlabels only; not physicalPCIe endpoint/wirebytes. Direction/source/destination unknownunlessexplicitretainedargs.',
        cached_INT4_state=qs,INT4_state_columns=['module_training','quant_state_training','layout','bits','dtype','fast_cache_is_None'],
        next_decision='Capturebudgetfailure retained. Choose nextwarmdecode-only tinywindow afterrealprefill, preservingnativepolicy/inputs. Useactualkernel names+Int4slots toidentifyexecutedfastlayout/dequant branches; no blanketM2fallbackclaim fromGEMV_MAX_ROWS alone.',
        unknown=dict(MFU=None,DRAM_bandwidth=None,PCIe_wire_bandwidth=None,sustained600=False,numerical_pipeline_qualification=False,quality=False,profiler_underload_overhead_qualified=False),
        CPU_limits=dict(max_AS_MiB=1800,max_event_buffer_MiB=4,source_file_streamed=True,seconds=time.monotonic()-began,maximum_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    OUT.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(dict(output=ref(OUT),events=events,categories=dict(categories),kernel_top=topkernel[:4],CPU_limits=record['CPU_limits'])))

if __name__=='__main__':main()
