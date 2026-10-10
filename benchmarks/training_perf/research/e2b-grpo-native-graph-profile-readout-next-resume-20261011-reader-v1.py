"""Default-off native Chrome trace decoder; actual read needs a separate root permit."""
import argparse
import ast
from collections import Counter,defaultdict
from decimal import Decimal,ROUND_FLOOR,ROUND_CEILING
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
PREFIX='e2b-grpo-native-graph-profile-readout-next-resume-20261011-'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_grpo_current_native_graph_profile_original_request_resume_20261011_gpu0_v1'
PROFILE=H/'e2b-grpo-current-native-graph-profile-next-resume-20261011-worker-v1.py'
PROFILE_SHA='2d236e1f3b0975407fd09ba719a0e924fbd40d2fb991a6ab3de201c845f475b0'
PROFILE_PREP=dict(path=str(H/'e2b-grpo-current-native-graph-profile-next-resume-20261011-preparation-v1.json'),
    bytes=58170,sha256='3a7f1ca7204e896af8e629c950aea470597daf61f1cb8624fec9783a1bc15366')
UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
LIMITS=dict(raw_bytes=128*2**20,metadata_bytes=8*2**20,source_bytes=4*2**20,
    single_metadata_bytes=2*2**20,event_count=1000000,report_bytes=2**20,
    actual_CPU=46,actual_RAM_bytes=4*2**30,actual_wall_seconds=120)
META=('job','launch','receipt','profile_runtime','actor_plan','native_plan','native_result',
      'http','tokenized','sampler','terminal','head','profile_start','profile_stop','original_packet','retained_request')
GPU_CATS={'kernel','gpu_memcpy','gpu_memset'}

def require(ok,message):
    if not ok:raise ValueError(message)

def pairs(rows):
    result={}
    for key,value in rows:
        require(key not in result,'Duplicate JSON key');result[key]=value
    return result

def parse(raw,trace=False):
    return json.loads(raw,object_pairs_hook=pairs,parse_float=Decimal if trace else float,
                      parse_constant=lambda value:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))

def identity(stat):return [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]
def complete_identity(stat):return identity(stat)+[stat.st_ctime_ns]

class Reads:
    def __init__(self):self.bytes=Counter();self.cache={};self.inodes={};self.raw_opens=0;self.records={}
    def read(self,reference,kind='metadata'):
        p=Path(reference['path']);require(p.is_absolute() and p.resolve()==p and not p.is_symlink(),'Canonical physical file before read')
        s=p.stat();size=s.st_size;cap=LIMITS['raw_bytes'] if kind=='raw' else LIMITS['single_metadata_bytes']
        require(size==reference['bytes'] and 0<size<=cap,'Exact bounded size before read')
        if 'stat' in reference:require(identity(s)==reference['stat'],'Pinned path stat before open')
        key=str(p)
        if key in self.cache:
            require(kind!='raw' and kind==self.records[key]['kind'] and complete_identity(s)==self.records[key]['full_stat'],'No raw reread/stable cached metadata')
            require(reference.get('sha256')==self.records[key]['sha256'],'Cached exact digest');return self.cache[key]
        inode=(s.st_dev,s.st_ino);require(inode not in self.inodes,'Physical alias rejected before second open')
        budget={'raw':LIMITS['raw_bytes'],'metadata':LIMITS['metadata_bytes'],'source':LIMITS['source_bytes']}[kind]
        require(self.bytes[kind]+size<=budget,'Aggregate pre-read budget')
        if kind!='raw':require(type(reference.get('sha256')) is str and len(reference['sha256'])==64,'Pinned metadata/source SHA')
        else:require(self.raw_opens==0 and (reference.get('sha256') is None or
                     type(reference.get('sha256')) is str and len(reference['sha256'])==64),'One raw pass and optional prior digest')
        fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
        if kind=='raw':self.raw_opens+=1
        self.inodes[inode]=key
        try:
            require(complete_identity(os.fstat(fd))==complete_identity(s),'FD/path identity before bytes')
            digest=hashlib.sha256();chunks=[];count=0
            while True:
                data=os.read(fd,min(2**20,size-count+1))
                if not data:break
                count+=len(data);self.bytes[kind]+=len(data);require(count<=size,'File grew during read');digest.update(data);chunks.append(data)
            require(count==size and complete_identity(os.fstat(fd))==complete_identity(s)
                    and p.resolve()==p and complete_identity(p.stat())==complete_identity(s),'FD/path/content identity after one pass')
        finally:os.close(fd)
        value=digest.hexdigest()
        self.records[key]=dict(path=key,bytes=size,sha256=value,stat=identity(s),full_stat=complete_identity(s),kind=kind)
        require(reference.get('sha256') in (None,value),'Actual SHA matches declared digest')
        raw=b''.join(chunks)
        if kind!='raw':self.cache[key]=raw
        return raw
    def json(self,ref):return parse(self.read(ref))


def interval(e):
    require(e['ph']=='X' and isinstance(e.get('args',{}),dict),'Complete event with object args')
    values=[Decimal(str(e[k])) for k in ('ts','dur')]
    require(all(v.is_finite() and v>=0 for v in values),'Finite nonnegative Chrome microseconds')
    return (int((values[0]*1000).to_integral_value(rounding=ROUND_FLOOR)),
            int(((values[0]+values[1])*1000).to_integral_value(rounding=ROUND_CEILING)))

def union(rows):
    result=[]
    for a,b in sorted(rows):
        if result and a<=result[-1][1]:result[-1]=(result[-1][0],max(b,result[-1][1]))
        else:result.append((a,b))
    return sum(b-a for a,b in result)

def concurrency(rows):
    boundaries=defaultdict(int)
    for a,b in rows:boundaries[a]+=1;boundaries[b]-=1
    active=peak=multi=0;last=None
    for at,delta in sorted(boundaries.items()):
        if last is not None and active>=2:multi+=at-last
        active+=delta;peak=max(peak,active);last=at
    require(active==0,'Complete interval sweep');return dict(peak_simultaneous_intervals=peak,overlap_ge2_ns=multi)


def decode(trace):
    rows=trace.get('traceEvents')
    require(isinstance(rows,list) and len(rows)<=LIMITS['event_count'],'Complete bounded Chrome event list')
    device=[];launches=defaultdict(list);cpu=[];annotations=[];ignored=Counter();kernel=defaultdict(lambda:[0,0]);streams=defaultdict(list)
    for e in rows:
        require(isinstance(e,dict) and isinstance(e.get('cat',''),str) and isinstance(e.get('name',''),str),'Well formed Chrome event')
        cat=e.get('cat','')
        if e.get('ph')!='X':
            require(cat not in GPU_CATS,'Truncated device event');ignored[str(e.get('ph'))]+=1;continue
        bounds=interval(e)
        if bounds[0]==bounds[1]:continue
        args=e.get('args',{})
        if cat in GPU_CATS:
            require(type(args.get('device')) is int and args['device']==0 and type(args.get('stream')) is int and args['stream']>=0,'Actual visible device0/stream mapping')
            device.append((e,bounds));streams[args['stream']].append(bounds)
            if cat=='kernel':kernel[e['name']][0]+=1;kernel[e['name']][1]+=bounds[1]-bounds[0]
        elif cat in ('cuda_runtime','cuda_driver'):
            cpu.append((e,bounds));corr=args.get('correlation')
            if type(corr) in (int,str):launches[str(corr)].append((e,bounds))
        elif cat=='user_annotation':annotations.append((e,bounds));cpu.append((e,bounds))
        elif cat not in ('gpu_user_annotation','overhead','external_correlation','cuda_sync','cuda_event'):
            cpu.append((e,bounds))
    require(device,'No complete device activity; attribution held')
    require(len(streams)<=512 and len(kernel)<=50000,'Bounded stream/kernel tables')
    intervals=[b for _,b in device];u=union(intervals);total=sum(b-a for a,b in intervals);first=min(a for a,b in intervals);last=max(b for a,b in intervals)
    model=[(e,b) for e,b in annotations if e['name']=='execute_context_0(0)_generation_1(1)']
    model_linked=launch_linked=conflicts=0;linked_ns=0
    for e,b in device:
        corr=e.get('args',{}).get('correlation')
        found=launches.get(str(corr),[]) if type(corr) in (int,str) else []
        if not found:continue
        if any(lb[0]>b[0] or launch.get('args',{}).get('device',0)!=0 for launch,lb in found):
            conflicts+=1;continue
        launch_linked+=1
        owners={m['name'] for launch,lb in found for m,mb in model
                if launch.get('pid')==m.get('pid') and launch.get('tid')==m.get('tid') and mb[0]<=lb[0]<=lb[1]<=mb[1]}
        if len(owners)==1:model_linked+=1;linked_ns+=b[1]-b[0]
        elif len(owners)>1:conflicts+=1
    names=defaultdict(lambda:[0,0])
    for e,(a,b) in cpu:names[(e.get('cat',''),e['name'])][0]+=1;names[(e.get('cat',''),e['name'])][1]+=b-a
    return dict(event_count=len(rows),captured_device_events=len(device),captured_device_envelope_ns=[first,last],
        captured_device_sum_ns=total,captured_device_union_ns=u,captured_device_envelope_idle_ns=last-first-u,
        idle_scope='Gaps only within captured device envelope; excludes before/after capture, not whole-request GPU idle or stall cause',
        stream_union_ns={str(k):union(v) for k,v in streams.items()},concurrency=concurrency(intervals),
        top_GPU_kernels=[dict(name=n,count=v[0],sum_ns=v[1]) for n,v in sorted(kernel.items(),key=lambda p:p[1][1],reverse=True)[:50]],
        top_CPU_events=[dict(category=k[0],name=k[1],count=v[0],sum_ns=v[1]) for k,v in sorted(names.items(),key=lambda p:p[1][1],reverse=True)[:50]],
        CPU_scope='Recorded host durations; nested sums double count and are never GPU durations or subtracted from launch latency',
        GPU_exact_launch_linked_events=launch_linked,GPU_unlinked_events=len(device)-launch_linked,
        native_model_annotation_count=len(model),model_correlated_GPU_events=model_linked,model_correlated_GPU_sum_ns=linked_ns,
        model_attribution_scope='Exact device correlation -> recorded launch -> same host lane native execute annotation; GPU may outlive asynchronous CPU bracket',
        correlation_conflicts=conflicts,whole_request_or_complete_cycle_ROI='UNKNOWN: source has per-model host annotations, no synchronized complete-request bracket',
        GPU_head_sampler_observer_attribution='UNKNOWN unless future source-bound annotations and exact causal correlation identify these phases',
        profile_overhead='UNKNOWN: one profiled native request, no matched unprofiled same-token control; do not subtract recorded launch or observer times',
        unclassified_categories=dict(ignored),qualification='Diagnostic captured scope only; no gain/MFU/BW/energy/fullcycle/quality')


def validators(plan,reads):
    source_map=plan['source_sha256']
    def raw(p):
        p=Path(p);require(str(p) in source_map,'Declared original source path')
        return reads.read(dict(path=str(p),bytes=p.stat().st_size,sha256=source_map[str(p)]),'source')
    def sha(p):raw(p);return reads.records[str(Path(p))]['sha256']
    class SourcePath(type(Path())):
        def read_bytes(self):return raw(self)
        def read_text(self,encoding=None,errors=None):return raw(self).decode(encoding or 'utf-8',errors or 'strict')
    def function(name,fn,ns):
        p=H/name;text=raw(p).decode();node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==fn)
        exec(compile(ast.get_source_segment(text,node),str(p)+':unchanged-metadata-validator','exec'),ns);return ns[fn]
    ns=dict(require=require,ast=ast,math=math,hashlib=hashlib,Path=SourcePath,HERE=SourcePath(H),sha=sha,
            __file__=str(H/'e2b_decode_graph_actor_worker_v2_resume_20261008.py'))
    chat=function('e2b_chat_capture_v1.py','parse_chat',dict(ns))
    head=function('e2b_decode_graph_actor_worker_v2_resume_20261008.py','check_head',dict(ns))
    observation=function('e2b_decode_graph_actor_worker_v2_resume_20261008.py','check_observation',dict(ns))
    binding=function('e2b-grpo-private-expand-actor-resume-20261011-worker-v1.py','check_binding',dict(ns,RUNTIME=SourcePath(H/'e2b-grpo-private-expand-actor-resume-20261011-runtime-v1.py')))
    name='e2b_reboot_committed_sampler_resume_20261008.py';p=H/name;constants={}
    for n in ast.parse(raw(p)).body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('RUNNER_SHA','MAX_DISCARDED_PREFILL_CALLS'):constants[n.targets[0].id]=ast.literal_eval(n.value)
    runner=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu_model_runner.py'
    require(source_map[str(runner)]==constants['RUNNER_SHA'],'Original native runner pin')
    committed=function(name,'validate_committed',dict(ns,**constants,RUNNER=runner,__file__=str(H/'e2b_batched_sampler_observer_resume_20261008.py')))
    return chat,head,observation,binding,committed


def native_closure(permit,reads,original_source_sha256):
    refs=permit['metadata'];require(set(refs)==set(META),'Exact native metadata inputs')
    paths=dict(job=JOB/'job.json',launch=JOB/'launch.json',receipt=JOB/'receipt.json',profile_runtime=JOB/'worker/profile-runtime.json',
        native_plan=JOB/'worker/native.plan.json',native_result=JOB/'worker/native/decode-graph-actor.json',http=JOB/'worker/native/original.http.json',
        tokenized=JOB/'worker/native/tokenize.json',sampler=JOB/'worker/native/original.sampler.json',head=JOB/'worker/native/realized-head.json',
        profile_start=JOB/'worker/native/profile-start.json',profile_stop=JOB/'worker/native/profile-stop.json')
    require(all(refs[k]['path']==str(p) for k,p in paths.items()),'Exact canonical job metadata locations')
    data={k:reads.json(r) for k,r in refs.items()};job,launch,receipt=data['job'],data['launch'],data['receipt'];runtime=data['profile_runtime'];plan=data['actor_plan']
    require(plan['source_sha256']==original_source_sha256,'Unchanged exact original127 source registry')
    require(receipt['exit_code']==0 and receipt['timed_out'] is False and receipt['reason']=='completed'
        and receipt['command']==launch['command'] and launch['job_sha256']==refs['job']['sha256'],'Actual C0/launch/job closure')
    require(runtime['status']=='NATIVE_GRAPH_PROFILE_METADATA_RETAINED_RAW_ATTRIBUTION_HELD'
        and runtime['actor_plan']==refs['actor_plan'] and runtime['native_arm_plan']==refs['native_plan']
        and runtime['native_result']==refs['native_result'] and runtime['profile_entry']['sha256']==PROFILE_SHA
        and runtime['profile_entry']['path']==str(PROFILE)
        and runtime['metadata_stage'] is True and runtime['raw_trace_independent_hash'] is False,'Actual profile metadata-stage closure')
    require(all(runtime[k] is False for k in ('performance_qualified','quality_qualified','whole_cycle_qualified','automatic_promotion','profiled_attribution_qualified')),'Profile qualification holds')
    trace=permit['trace'];require(trace['path']==runtime['trace_inventory']['path'] and trace['bytes']==runtime['trace_inventory']['bytes']
        and trace['stat']==runtime['trace_inventory']['stat'],'Actual producer trace inventory pin')
    require(Path(trace['path']).parent==JOB/'worker/native/torch-profile' and Path(trace['path']).name.endswith('.pt.trace.json'),'Exact native profiler directory')
    result=data['native_result'];expected=dict(plan,schema='e2b_decode_graph_actor_plan_v1',private_expand_schema='e2b_private_registered_expand_arm_v1',graph_arm='graph',expand_arm='native',arms=['original'],current_root_boot_id=launch['boot_id'])
    require(data['native_plan']==expected and result['plan_sha256']==refs['native_plan']['sha256']
        and result['entry_sha256']==PROFILE_SHA and result['status']=='SINGLE_ARM_DECODE_GRAPH_PROBE_RETAINED'
        and result['UUID']==UUID==plan['UUID']==launch['uuids'][0] and result['physical_GPU']==0
        and result['boot_id']==launch['boot_id'] and result['sampling_arithmetic_changed'] is False,'Original native graph/request/device/entry identity')
    require(len(result['arms'])==1,'One original native arm');row=result['arms'][0]
    require(row['arm']=='original' and row['sampler_path']==refs['sampler']['path'] and row['sampler_sha256']==refs['sampler']['sha256']
        and row['terminal_path']==refs['terminal']['path'] and row['terminal_sha256']==refs['terminal']['sha256'],'Bound actual sampler/terminal')
    require(Path(refs['terminal']['path']).parent==JOB/'worker/native/engine-terminals','Exact engine terminal parent')
    http=data['http'];body,response=(parse(http[k]) for k in ('request_utf8','response_utf8'));terminal=data['terminal']
    tokenized=data['tokenized'];prompt=parse(tokenized['response_utf8'])['tokens'];sampler=data['sampler'];witness=parse(sampler['response_utf8'])['results'][0]
    head_record=data['head'];head=parse(head_record['response_utf8'])['results'][0]
    require(all(r['HTTP_status']==200 for r in (http,tokenized,sampler,head_record,data['profile_start'],data['profile_stop'])),'Actual HTTP/RPC successes')
    require(data['profile_start']['method']==data['profile_stop']['method']=='profile'
        and data['profile_start']['args']==[True,'E2B_GRAPH_DECODE_DIAGNOSTIC'] and data['profile_stop']['args']==[False],'Exact actual profile RPC start/stop')
    chat,check_head,observe,binding,committed=validators(plan,reads)
    p,tokens,q=chat(body,response,terminal);check_head(head,'graph');graph=observe(witness,'graph');binding(head['private_expand_binding'],'native');binding(witness['private_expand_binding'],'native');committed(witness)
    require(p==prompt and tokens==row['token_ids'] and q==row['raw_q'] and len(tokens)==row['completion_tokens']==len(witness['steps'])
        and [s['sampled_token_id'] for s in witness['steps']]==tokens and [s['raw_model_logprob'] for s in witness['steps']]==q,'Original represented prompt/token/q/native sampler equality')
    packet=data['original_packet'];require(refs['original_packet']==plan['original_eight_request_packet'],'Original packet pin')
    retained=plan['retained_HTTP_request'];require(all(refs['retained_request'][k]==retained[k] for k in ('path','sha256')),'Retained original HTTP pin')
    original=parse(data['retained_request']['request_utf8']);require({k:v for k,v in body.items() if k!='request_id'}=={k:v for k,v in original.items() if k!='request_id'},'Exact original request except fresh request ID')
    require(body['model']==packet['identity']['actor_alias'] and body['seed']==packet['seeds'][0]==731731
        and body['max_tokens']==512 and body['temperature']==body['top_p']==1 and body['top_k']==0
        and not body.get('stream',False) and witness['all_passed'] is True
        and all(s['requested_and_effective_neutral'] is True and s['full_vocab_logits_byte_equal'] is True
            and s['raw_FP32_logits_sha256']==s['actual_TopKTopP_input_sha256']
            and s['actual_sampling_seed']==731731 and s['lora_id']==1 for s in witness['steps']),'Original neutral sampler/seed/LoRA semantics')
    require(http['request_wall_seconds']==row['request_wall_seconds']>0 and terminal['API_server_pid']==result['actor_PID']
        and head['worker_pid']==witness['worker_pid'],'Actual request clock and process join')
    require(all(result[k] is False for k in ('learner_launched','real_episode_or_grader_launched','performance_qualified','whole_cycle_qualified','quality_qualified','automatic_promotion'))
        and result['optimizer_updates']==0,'Original actor-only qualification holds')
    stopped={r['pid'] for r in result['stopped_owned_processes']};require({result['actor_PID'],witness['worker_pid']}<=stopped
        and not result['final_snapshot']['active_lab_jobs'] and result['final_snapshot']['gpus']['0']['owners']==result['baseline_snapshot']['gpus']['0']['owners'],'Recorded owned cleanup/final owner restoration')
    return dict(completion_tokens=len(tokens),prompt_tokens=len(p),request_wall_seconds=row['request_wall_seconds'],
        descriptive_profiled_generated_tokens_per_second=len(tokens)/row['request_wall_seconds'],startup_seconds=result['startup_seconds'],
        graph=graph,original_request_and_sampler_joined=True,owned_cleanup_metadata_joined=True,
        clock_scope='Profiled HTTP wall includes owner/resource gates, transport, prefill, decode, sampler and passive observers; excludes startup/activation/tokenize/reset/arming/profile start-stop/witness/cleanup',
        comparison_eligible=False,whole_GRPO_cycle='UNKNOWN: no tool episode/reward/K6/learner/update')


def run(permit,reads):
    require(permit['schema']=='e2b_native_graph_profile_reader_root_permit_v1' and permit['root_authorized_once'] is True
        and permit['limits']==LIMITS and permit['reader']['path']==str(Path(__file__)),'Exact root readout permit/self/cost')
    require(permit['job']==str(JOB) and permit['output']==str(H/(PREFIX+'actual-report-v1.json')),'Exact canonical job/report namespace')
    reader=reads.read(permit['reader'],'source');require(hashlib.sha256(reader).hexdigest()==permit['reader']['sha256'],'Reader source pin')
    reads.read(dict(path=str(PROFILE),bytes=PROFILE.stat().st_size,sha256=PROFILE_SHA),'source')
    review=reads.json(permit['independent_review']);cost=reads.json(permit['root_cost'])
    require(review['source_review_passed'] is True and review['blockers']==[] and review['reviewed_source_sha256'].get(str(Path(__file__)))==permit['reader']['sha256'],'Independent exact source review')
    require(cost['limits']==LIMITS and cost['decision']=='diagnostic_native_graph_trace_only' and cost['root_authorized'] is True,'Separate predeclared actual trace cost')
    prep=reads.json(PROFILE_PREP)
    require(all(review['reviewed_source_sha256'].get(p)==d for p,d in prep['source_sha256'].items()),'Complete original/profile provider map in published reader review')
    native=native_closure(permit,reads,prep['original_actor_source_sha256'])
    trace=decode(parse(reads.read(permit['trace'],'raw'),trace=True))
    return dict(schema='e2b_native_graph_profile_actual_readout_v1',passed=True,native=native,trace=trace,
        raw_trace=reads.records[permit['trace']['path']],raw_opens=reads.raw_opens,read_bytes=dict(reads.bytes),
        metadata_evidence=permit['metadata'],reader=permit['reader'],root_cost=permit['root_cost'],independent_review=permit['independent_review'],
        all_quality_fit_gain_cycle_MFU_BW_energy_held=True,profiled_timing_excluded_from_performance_series=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--permit');parser.add_argument('--permit-sha')
    args=parser.parse_args()
    if not args.run:
        require(not args.permit and not args.permit_sha,'Default-off has no inputs');print(json.dumps(dict(default_off=True,raw_reads=0,GPU_calls=0)));return
    require(os.sched_getaffinity(0)=={LIMITS['actual_CPU']} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
        and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Actual CPU46/empty CUDA/math1')
    resource.setrlimit(resource.RLIMIT_AS,(LIMITS['actual_RAM_bytes'],LIMITS['actual_RAM_bytes']))
    reads=Reads();p=Path(args.permit);require(p.is_absolute() and p.stat().st_size<=LIMITS['single_metadata_bytes'],'Permit stat cap before read')
    permit=reads.json(dict(path=str(p),bytes=p.stat().st_size,sha256=args.permit_sha));out=H/(PREFIX+'actual-report-v1.json')
    require(not out.exists(),'Create-only actual report')
    failure=H/(PREFIX+'actual-failure-v1.json');require(not failure.exists(),'Retain first actual-phase failure; no repeated raw invocation')
    start=time.perf_counter()
    try:report=run(permit,reads)
    except BaseException as error:
        encoded=json.dumps(dict(schema='e2b_native_profile_readout_failure_v1',passed=False,error=repr(error),raw_opens=reads.raw_opens,
            read_bytes=dict(reads.bytes),completed_reads=reads.records,permit=str(p),wall_seconds=time.perf_counter()-start),indent=2,sort_keys=True).encode()+b'\n'
        require(len(encoded)<=LIMITS['report_bytes'],'Compact failure cap')
        with failure.open('xb') as f:f.write(encoded)
        raise
    report['CPU_cost']=dict(wall_seconds=time.perf_counter()-start,max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    encoded=json.dumps(report,indent=2,sort_keys=True,allow_nan=False).encode()+b'\n';require(len(encoded)<=LIMITS['report_bytes'],'Compact report cap')
    with out.open('xb') as f:f.write(encoded)
    print(json.dumps(dict(path=str(out),bytes=len(encoded),sha256=hashlib.sha256(encoded).hexdigest())))

if __name__=='__main__':main()
