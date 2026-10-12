"""Bounded streaming CPU diagnosis of a retained oversize, failed profile capture."""
import argparse,array,collections,hashlib,json,math,os,resource,signal,time
from datetime import datetime,timezone
from pathlib import Path
H=Path(__file__).resolve().parent
B=H.parents[1]/'results/training_perf'
LABEL='baseline32k-unsloth-E2B-copy-profile-v12'
OUT=H/'baseline32k-unsloth-E2B-generation-profiletrace-readout-v12.json'

def events(path):
    """Decode each complete event without loading or truncating the original trace."""
    decoder=json.JSONDecoder();buffer='';position=0
    with path.open(encoding='utf-8') as file:
        while '"traceEvents": [' not in buffer:
            part=file.read(65536);assert part and len(buffer)<1024*1024;buffer+=part
        start=buffer.index('"traceEvents": [');header=json.loads(buffer[:start]+'"traceEvents": []}')
        position=start+len('"traceEvents": [');yield None,header
        while True:
            while position<len(buffer) and buffer[position] in ' \r\n\t,':position+=1
            if position<len(buffer) and buffer[position]==']':
                footer=buffer[position+1:]+file.read(1024*1024+1)
                assert len(footer)<=1024*1024, 'Bounded JSONfooter'
                footer=json.loads('{'+footer.lstrip(' \r\n\t,'))
                yield None,dict(_trace_footer=footer)
                return
            try:value,end=decoder.raw_decode(buffer,position)
            except json.JSONDecodeError:
                buffer=buffer[position:];position=0
                part=file.read(65536);assert part,'Incomplete JSON event'
                assert len(buffer)<4*1024*1024,'One event exceeds bounded decoder buffer'
                buffer+=part;continue
            position=end;yield value,None
            if position>512*1024:buffer=buffer[position:];position=0

def merged(flat):
    rows=sorted(zip(flat[::2],flat[1::2]));result=[]
    for left,right in rows:
        if result and left<=result[-1][1]:result[-1][1]=max(result[-1][1],right)
        else:result.append([left,right])
    return result

def total(rows):return sum(right-left for left,right in rows)
def intersection(left,right):
    i=j=0;answer=0
    while i<len(left) and j<len(right):
        answer+=max(0,min(left[i][1],right[j][1])-max(left[i][0],right[j][0]))
        if left[i][1]<right[j][1]:i+=1
        else:j+=1
    return answer
def stats(values):
    if not values:return None
    values=sorted(values);return dict(count=len(values),minimum=values[0],median=(values[(len(values)-1)//2]+values[len(values)//2])/2,maximum=values[-1],sum=sum(values))

def run():
    assert os.sched_getaffinity(0)=={43} and not OUT.exists()
    # Declared before consuming the trace: this analysis cannot qualify the failed capture.
    cost=dict(CPU=43,RAM_hard_MiB=1536,wall_limit_seconds=90,input_file_limit_bytes=384*2**20,decoder_buffer_limit_bytes=4*2**20,
        decision='Diagnose captured kernel/CPU/copy/compile scopes without a new GPU run; keep16MiB acceptance failure separately from native2callbacks/1genuine update.',framework_GPU_Docker_AP_queue_Git_tensor_payload_calls=0)
    resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,1536*2**20))
    def deadline(*args):raise TimeoutError('CPU trace analysis90s bound')
    signal.signal(signal.SIGALRM,deadline);signal.alarm(90);began=time.monotonic()
    reference=B/LABEL/'reference.json';r=json.loads(reference.read_text());assert r['closed']
    closed=H/'baseline32k-unsloth-E2B-copy-profile-closed-readout-v12.json';join=json.loads(closed.read_text())
    path=reference.parent/'generation-first-training.trace.json';stat=path.stat();assert stat.st_size<=cost['input_file_limit_bytes']
    assert stat.st_size==join['generation_profile_capture']['trace']['bytes'] and stat.st_size>16*2**20
    categories=collections.Counter();duration=collections.Counter();kernels=collections.defaultdict(lambda:array.array('d'));CPU=array.array('d');compiler=array.array('d')
    kernel_names=collections.defaultdict(lambda:[0,0.]);CPU_names=collections.defaultdict(lambda:[0,0.]);compiler_names=collections.defaultdict(lambda:[0,0.]);copy_names=collections.defaultdict(lambda:[0,0.,0,0]);runtime_names=collections.defaultdict(lambda:[0,0.])
    copy_examples=[];kernel_examples=[];metadata_labels={};trace_window=None;header=None;footer=None;event_count=0
    GPU_activity=collections.defaultdict(lambda:array.array('d'))
    for event,head in events(path):
        if head is not None:
            if '_trace_footer' in head:footer=head['_trace_footer']
            else:header=head
            continue
        event_count+=1;cat=event.get('cat','');name=event.get('name','');categories[cat]+=1
        if event.get('ph')=='M' and name=='process_labels':metadata_labels[str(event.get('pid'))]=event.get('args',{}).get('labels')
        if event.get('ph')!='X':continue
        ts=event.get('ts');dur=event.get('dur');assert isinstance(ts,(int,float)) and isinstance(dur,(int,float)) and math.isfinite(ts) and math.isfinite(dur) and dur>=0
        end=ts+dur;duration[cat]+=dur;args=event.get('args',{})
        if cat=='Trace':trace_window=[ts,end]
        if cat in ('kernel','gpu_memcpy','gpu_memset') and args.get('device') is not None:
            GPU_activity[str(args['device'])].extend((ts,end))
        if cat=='kernel':
            device=str(args.get('device'));kernels[device].extend((ts,end));row=kernel_names[(device,name)];row[0]+=1;row[1]+=dur
            if len(kernel_examples)<4:kernel_examples.append(dict(name=name,device=device,args=args))
        if cat in ('cpu_op','user_annotation'):
            CPU.extend((ts,end));row=CPU_names[name];row[0]+=1;row[1]+=dur
        if cat in ('cuda_runtime','cuda_driver'):
            row=runtime_names[name];row[0]+=1;row[1]+=dur
        if 'memcpy' in cat.lower() or 'memcpy' in name.lower() or 'memset' in cat.lower():
            row=copy_names[(cat,name)];row[0]+=1;row[1]+=dur
            byte_value=next((args[k] for k in ('bytes','Bytes','size','Size') if k in args and isinstance(args[k],(int,float))),None)
            if byte_value is not None:row[2]+=byte_value;row[3]+=1
            if len(copy_examples)<12:copy_examples.append(dict(cat=cat,name=name,args=args))
        if cat in ('cpu_op','user_annotation') and any(word in name.lower() for word in ('compile_inner','compile_fx','graphlowering','inductor','scheduler.codegen')):
            compiler.extend((ts,end));row=compiler_names[name];row[0]+=1;row[1]+=dur
    assert header and trace_window and footer is not None and time.monotonic()-began<90
    merged_kernels={device:merged(rows) for device,rows in kernels.items()};CPU_union=merged(CPU);compiler_union=merged(compiler)
    activity_union={device:merged(rows) for device,rows in GPU_activity.items()}
    all_activity=array.array('d')
    for rows in activity_union.values():
        for left,right in rows:all_activity.extend((left,right))
    global_activity=merged(all_activity)
    def rows_top(values,limit=35):
        return [dict(name=str(key),count=value[0],summed_event_us=value[1]) for key,value in sorted(values.items(),key=lambda row:row[1][1],reverse=True)[:limit]]
    span=trace_window[1]-trace_window[0]
    GPU={}
    for device,rows in merged_kernels.items():
        gaps=[right[0]-left[1] for left,right in zip(rows,rows[1:])]
        GPU[device]=dict(kernel_count=sum(value[0] for (dev,name),value in kernel_names.items() if dev==device),merged_active_us=total(rows),captured_span_us=span,captured_kernel_active_fraction=total(rows)/span,
            uncovered_gaps_us=stats(gaps),largest_uncovered_gaps=[dict(start_trace_us=left[1],end_trace_us=right[0],duration_us=right[0]-left[1]) for left,right in sorted(zip(rows,rows[1:]),key=lambda pair:pair[1][0]-pair[0][1],reverse=True)[:8]],
            top_kernel_names=rows_top({name:value for (dev,name),value in kernel_names.items() if dev==device}),scope='Captured kernel interval union only. Not SMbusy/MFU/occupancy or unseen GPU work; gaps may include copies, waits, hostdispatch and compilation.')
    overlap={left+':'+right:intersection(merged_kernels[left],merged_kernels[right]) for left in merged_kernels for right in merged_kernels if left<right}
    after=path.stat();assert (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
    profile=r['generation_profile'];calls=profile['calls'];host=[(call['end_ns']-call['start_ns'])/1e6 for call in calls]
    assert profile['activities']==['CUDA'] and profile['warmup_returns']==2 and len(calls)==8
    assert all(call['input_shapes']['inputs_embeds']==[2,1,1536] for call in calls)
    assert r['passed'] and r['actual_global_step']==2 and r['verified_genuine_GRPO_updates']>=1
    joined=join['allocation'];device_map={str(i):dict(physical_GPU=joined['physical_GPUs'][i],UUID=uuid) for i,uuid in enumerate(joined['UUIDs'])}
    assert set(kernels)<=set(device_map)
    digest=hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda:file.read(1024*1024),b''):digest.update(block)
    assert digest.hexdigest()==join['generation_profile_capture']['trace']['sha256']
    assert path.stat().st_mtime_ns==stat.st_mtime_ns
    dominant=dict(decoder_placement=join['decoder_placement'],recorded_attn_kernel_sum_us=sum(value[1] for (device,name),value in kernel_names.items() if 'fmha_cutlass' in name),recorded_tiny_GEMM_kernel_sum_us=sum(value[1] for (device,name),value in kernel_names.items() if 'wmma_tensorop_bf16' in name),next_decision='First sourceauditusefuldecoderplacement vs inactive towers and staticKV shapes/mask lengths. Currentbody effectivelylogical0; manytinylaunches and longmem-efficientattention dominate recordedwork. Remaininggaps requireCPU/causalstagejoins; noallCPUwait/idle/MFU assertion. No trainingrerunjusttoshrinktrace.')
    report=dict(schema='baseline32k_unsloth_E2B_generation_profiletrace_readout_v12',created_UTC=datetime.now(timezone.utc).isoformat(),status='WARMED_OVERSIZE_TRACE_DIAGNOSTIC_NATIVE_FUNCTIONAL_PASS',predeclared_cost=cost,evidence=dict(closed_join=str(closed),closed_join_SHA256=hashlib.sha256(closed.read_bytes()).hexdigest(),trace=join['generation_profile_capture']['trace'],source_reference=str(reference)),all_events_streamed_without_truncation=True,JSON_header_and_footer_validated=True,event_count=event_count,header=header,footer=footer,device_map=device_map,process_label_metadata=metadata_labels,
        trace_window_us=trace_window,event_categories=dict(categories),category_summed_duration_us=dict(duration),CPU_operator_union_us=total(CPU_union),top_CPU_ops=rows_top(CPU_names),compile_annotation_union_us=total(compiler_union),top_compile_annotations=rows_top(compiler_names),GPU_captured_kernel_intervals=GPU,GPU_kernel_overlap_us=overlap,
        GPU_recorded_activity_union_us={device:total(rows) for device,rows in activity_union.items()},any_GPU_recorded_activity_union_us=total(global_activity),
        GPU_recorded_activity_overlap_us={left+':'+right:intersection(activity_union[left],activity_union[right]) for left in activity_union for right in activity_union if left<right},
        requested_activities=profile['activities'],CPU_operator_scope='CUDA-only requested. Recorded CPU annotations/runtimeAPI intervals, if present, are partial observermetadata; absentCPU events do notprove CPUidle or no compile.',
        transfers=[dict(category=cat,name=name,count=value[0],summed_duration_us=value[1],reported_bytes_sum=value[2] if value[3] else None,events_with_byte_fields=value[3]) for (cat,name),value in copy_names.items()],transfer_examples=copy_examples,top_CUDA_runtime_driver_scopes=rows_top(runtime_names),kernel_examples=kernel_examples,
        host_calls=dict(native_inner_return_count=len(calls),skipped_native_return_count=profile['warmup_returns'],all_captured_input_shape=calls[0]['input_shapes'],decode_ms=stats(host),adjacent_host_gaps_ms=stats([(right['start_ns']-left['end_ns'])/1e6 for left,right in zip(calls,calls[1:])]),scope='Hostmonotonic call intervals. No earned monotonic-to-CUPTI timestamp offset: percall GPUkernel assignments remainunknown.'),
        dominant_bottleneck_evidence=dominant,cached_quant_metadata=profile.get('quant_state_snapshots'),capture_acceptance=dict(declared_limit_bytes=16*2**20,actual_trace_bytes=stat.st_size,passed=False,native_generation_returned=all(item['status']=='returned' for item in r['generation']),native_training_continued=True,learner_updates=r.get('verified_genuine_GRPO_updates'),methods_restored=profile['restored'],native_worker_error=r.get('error'),original_profile_failure_retained=profile['errors'],stop_confirmed=profile['profiler_stop_confirmed']),
        qualification=dict(MFU=None,physical_wire_bandwidth=None,hardware_limit=None,speedup=None,functional_completecycle=True,quality=None),limitations=['Eight one-token decode calls after2returnednativeforwards, CUDA-only requested; compilation/control-path gaps not measured without CPU trace. No controlled speed comparison.', 'Nested CPU/compile sums overlap; union durations reported separately.', 'CUDA memcpy payload names/bytes do not establish direct P2P PCIeroute or cablebandwidth.', 'CUPTI device ids must join actualUUIDs fromadmission; metadata-onlyextraGPUprocesslabels are not evidence ofcompute.', 'Native2callbacks/1genuine update are separate functional evidence; whole600/full32Koccupancy/quality/usefulFLOPs remainunqualified.', 'Graph replay/runtime scopes, if present, are recorded only; no assumption of faithful graphkernel timestamps or host↔GPUclock mapping.'],seconds=time.monotonic()-began)
    with OUT.open('x') as output:json.dump(report,output,indent=2);output.write('\n')
    signal.alarm(0);print(json.dumps(dict(path=str(OUT),sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(),seconds=report['seconds'],events=event_count)))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--read',action='store_true')
    if parser.parse_args().read:run()
    else:print('{"default_off":true,"framework_GPU_Docker_calls":0}')
