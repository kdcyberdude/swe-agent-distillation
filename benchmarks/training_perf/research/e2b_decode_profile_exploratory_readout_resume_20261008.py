"""Default-off bounded diagnosis of the retained oversized decode trace only."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import resource
import signal
import time

import e2b_decode_profile_readout_resume_20261008 as basis
from e2b_pointer_profile_readout_v2_resume_20261008 import trace_events, intervals_union

HERE=Path(__file__).resolve().parent
TRACE_CAP=128*2**20
OLD_CAP=64*2**20


def require(value,message):
    if not value:raise ValueError(message)


def header(path):
    text=''
    with Path(path).open() as stream:
        while True:
            block=stream.read(65536);require(block,'Missing trace array');text+=block
            match=re.search(r'"traceEvents"\s*:\s*\[',text)
            if match:return json.loads(text[:match.start()].rstrip().rstrip(',')+'}')
            require(len(text)<=8*2**20,'Trace header bound')


def finite_duration(event):
    duration=event.get('dur');timestamp=event.get('ts')
    require(type(duration) in (int,float) and type(timestamp) in (int,float)
        and math.isfinite(duration) and math.isfinite(timestamp) and duration>=0,'Finite complete trace event required')
    return duration,timestamp


def summarize(path,worker_pid):
    top=header(path);devices=top.get('deviceProperties',[])
    require(len(devices)==1 and devices[0]['computeMajor']==12 and devices[0]['computeMinor']==0,'One SM120 trace device required')
    categories=Counter();kernel_pid=set();cpu_pid=set();kernel_groups={};shape_groups={};annotations=[];intervals=[]
    copy_groups={};external_cpu=defaultdict(set);kernels=[];launch_correlations=defaultdict(set)
    for event in trace_events(path):
        category=event.get('cat');categories[category]+=1;name=event.get('name','');args=event.get('args',{})
        if category not in ('kernel','gpu_memcpy','gpu_memset','cpu_op','user_annotation','cuda_runtime'):continue
        if event.get('ph')!='X':continue
        duration,timestamp=finite_duration(event)
        if category=='cpu_op':
            cpu_pid.add(event['pid']);dims=args.get('Input Dims');key=json.dumps([name,dims],sort_keys=True,separators=(',',':'))
            require(len(shape_groups)<10000 or key in shape_groups,'Shape aggregation bound')
            row=shape_groups.setdefault(key,dict(name=name,Input_Dims=dims,count=0,inclusive_duration_us=0.))
            row['count']+=1;row['inclusive_duration_us']+=duration
            if args.get('External id') is not None:external_cpu[(event['pid'],args['External id'])].add(key)
        elif category=='user_annotation':
            require(len(annotations)<10000,'Annotation bound')
            annotations.append(dict(name=name,PID=event['pid'],TID=event['tid'],start_us=timestamp,duration_us=duration))
        elif category=='cuda_runtime' and args.get('correlation') is not None:
            launch_correlations[args['correlation']].add((event['pid'],args.get('External id')))
        elif category=='kernel':
            require(args.get('device')==0,'Unleased trace device')
            kernel_pid.add(event['pid']);row=kernel_groups.setdefault(name,dict(name=name,count=0,duration_us=0.))
            row['count']+=1;row['duration_us']+=duration;intervals.append((timestamp,timestamp+duration))
            require(len(kernels)<250000,'Kernel event bound')
            kernels.append((name,duration,args.get('correlation'),args.get('External id')))
        else:
            key=json.dumps([category,name,args.get('bytes')],separators=(',',':'))
            row=copy_groups.setdefault(key,dict(category=category,name=name,bytes_per_event=args.get('bytes'),count=0,duration_us=0.))
            row['count']+=1;row['duration_us']+=duration
    require(kernel_groups and len(kernel_pid)==1 and cpu_pid=={worker_pid},'One actual worker CPU/CUDA trace required')
    joined=Counter();matched=0.;unmatched=0.;ambiguous=0.
    for name,duration,correlation,external in kernels:
        candidates=set()
        for pid,cpu_external in launch_correlations.get(correlation,()):
            if pid==worker_pid and cpu_external is not None:candidates.update(external_cpu.get((pid,cpu_external),()))
        if not candidates and external is not None:candidates.update(external_cpu.get((worker_pid,external),()))
        if len(candidates)==1:joined[next(iter(candidates))]+=duration;matched+=duration
        elif candidates:ambiguous+=duration
        else:unmatched+=duration
    executions=[row for row in annotations if re.fullmatch(r'execute_context_\d+\(\d+\)_generation_\d+\(\d+\)',row['name'])]
    require(all(row['PID']==worker_pid for row in executions),'Worker annotations belong to another process')
    matrices=[]
    for row in shape_groups.values():
        if row['name'] not in ('aten::mm','aten::addmm','aten::bmm'):continue
        dims=row['Input_Dims'];matrices.append({**row,'kernel_duration_us_by_unique_external_correlation':joined.get(json.dumps([row['name'],dims],sort_keys=True,separators=(',',':')),0.)})
    return dict(trace_header=top,event_category_counts=dict(categories),actual_worker_PID=worker_pid,
        CUDA_event_PIDs=sorted(kernel_pid),actual_worker_execution_annotations=executions,
        recorded_worker_execution_count=len(executions),source_expected_worker_execution_count=16,
        observed_execution_count_matches_declared16=len(executions)==16,
        kernel_count=len(kernels),kernel_duration_sum_us=math.fsum(row['duration_us'] for row in kernel_groups.values()),
        kernel_interval_union_us=intervals_union(intervals),
        kernel_groups=sorted(kernel_groups.values(),key=lambda row:-row['duration_us']),
        CPU_Input_Dims_groups=sorted(shape_groups.values(),key=lambda row:-row['inclusive_duration_us']),
        matrix_CPU_Input_Dims=sorted(matrices,key=lambda row:-row['inclusive_duration_us']),
        copies_and_memsets=sorted(copy_groups.values(),key=lambda row:-row['duration_us']),
        kernel_external_correlation_duration_us=dict(unique=matched,ambiguous=ambiguous,unmatched=unmatched),
        CPU_inclusive_times_overlap=True,kernel_sums_may_overlap=True,
        raw_correlations_establish_internal_dtype_or_full_model_causal_bottleneck=False,
        M1_assumed=False,observer_full_committed_q_qualified=False)


def analyze(plan):
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False,'Root CPU admission required')
    require(plan['trace_byte_cap']==TRACE_CAP and plan['preserved_original_trace_byte_cap']==OLD_CAP,'Fixed prospective exploratory scope required')
    require(plan['CPU_budget']==dict(threads=2,RAM_GiB=2,seconds=120),'Fixed CPU budget')
    for path,digest in plan['source_sha256'].items():require(basis.sha(path)==digest,'Pinned source changed')
    old=basis.pin(plan['original_CPU_readout']);old_result=basis.pin(plan['original_failure_result'])
    job,executed,runtime,receipt=basis.admitted(old)
    require(old_result['status']=='PARTIAL_ACTOR_ONLY_FAILURE_RETAINED' and receipt['exit_code']==1
        and runtime['status']=='FAILURE_RETAINED' and runtime['error']=='ValueError: Exactly one bounded raw worker trace required'
        and runtime['arms']==[],'Exact unqualified trace-cap failure required')
    require(runtime['profiler_config']==basis.profile_config(job/'worker'),'Original profiler config differs')
    for filename,args in [('profile-start.json',[True,'E2B_SMALL_GRPO_DECODE']),('profile-stop.json',[False])]:
        call=basis.read(job/'worker'/filename);require(call['method']=='profile' and call['args']==args and call['HTTP_status']==200
            and json.loads(call['response_utf8'])=={'results':[None]},'Successful exact original profiler RPC required')
    head=json.loads(basis.read(job/'worker/realized-head.json')['response_utf8'])['results'][0]
    from e2b_cycle_runtime_witness_v1 import check_realized
    check_realized(head);require(head['CUDA_VISIBLE_DEVICES']==basis.UUID,'Original head GPU routing')
    directory=job/'worker/torch-profile';files=sorted(directory.rglob('*'))
    require(directory.is_dir() and not any(path.is_symlink() for path in files),'Nonsymlink trace directory')
    files=[path for path in files if path.is_file()]
    require(len(files)==1 and files[0].name.endswith('.pt.trace.json') and OLD_CAP<files[0].stat().st_size<=TRACE_CAP,'Exploratory oversized original trace required')
    path=files[0];digest=basis.sha(path);summary=summarize(path,head['worker_pid'])
    require(basis.sha(path)==digest,'Immutable trace changed during streaming')
    return dict(schema='e2b_decode_profile_exploratory_readout_v1',status='OVERSIZED_ORIGINAL_TRACE_DIAGNOSED',
        original_GPU_receipt=receipt,original_failure_result=plan['original_failure_result'],original64MiB_gate_pass=False,
        separate_exploratory_trace_pin=dict(path=str(path),sha256=digest,bytes=path.stat().st_size),
        exploratory_trace_cap_bytes=TRACE_CAP,summary=summary,
        original_full_arm_density_qualification_missing_because_trace_guard_preceded_take_witness=True,
        full_actor_sampler_qualified=False,performance_qualified=False,whole_cycle_qualified=False,
        quality_qualified=False,hardware_limit=False,automatic_promotion=False,
        scope='Retained raw trace diagnosis only. No GPU rerun; no repaired original64MiB gate or full sampler qualification.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","GPU_calls":0}');return
    began=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    require(len(__import__('os').sched_getaffinity(0))==2,'Exactly2 inherited CPU cores')
    def expired(*_):raise TimeoutError('Original120s exploratory CPU budget')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,120)
    result=analyze(basis.read(args.plan));result['CPU_resources']=dict(seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,threads=2,GPU_calls=0,framework_imports=0)
    require(result['CPU_resources']['seconds']<=120,'CPU wall budget')
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')


if __name__=='__main__':main()
