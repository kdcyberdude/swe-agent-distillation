"""Default-off stdlib source/receipt/selected-byte readout of one softmax screen."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import re
import signal
import statistics
import struct
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREP=HERE/'e2b_softmax_resource_preparation_v1.json'
CPU_PREP=HERE/'e2b_softmax_resource_readout_preparation_v1.json'
CPU_ADMITTED=HERE/'e2b_softmax_resource_readout_admitted_plan_v2.json'
GPU_PLAN=HERE/'e2b_softmax_resource_admitted_plan_v2.json'
LABEL='e2b_softmax_resource_head_interleave_resume_20261008_gpu5_v2'
UUID='GPU-1738707b-dfa6-96df-839a-a291d4272011'


def require(value,message):
    if not value:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def archived(job,manifest,path):
    digest=manifest['source_sha256'][str(path)];result=job/'sources'/digest
    require(result.is_file() and not result.is_symlink() and sha(result)==digest,'Actual archived source changed: '+str(path));return result


def blocks(value):
    raw=value['blocks'];stop=value['early_stop_more_than20pct_slower']
    require(len(raw)==(4 if stop else 12),'Complete3ABBA or declared first-cycle stop required')
    for i,block in enumerate(raw):
        require(block['cycle']==i//4 and block['arm']==('native','candidate','candidate','native')[i%4] and block['calls']==16,'Original ABBA count/order differs')
        require(all(isinstance(block[k],(int,float)) and math.isfinite(block[k]) and block[k]>0 for k in ('CUDA_event_ms_per_call','synchronized_wall_ms_per_call')),'Invalid raw complete API duration')
    summary={};cycles=[]
    for metric in ('CUDA_event_ms_per_call','synchronized_wall_ms_per_call'):
        native=statistics.median(v[metric] for v in raw if v['arm']=='native');candidate=statistics.median(v[metric] for v in raw if v['arm']=='candidate')
        summary[metric]=dict(native_median=native,candidate_median=candidate,native_over_candidate=native/candidate)
    require(value['summary']==summary,'Worker timing summary must independently reproduce')
    for i in range(len(raw)//4):
        group=raw[i*4:i*4+4];cycles.append({k:statistics.median(v[k] for v in group if v['arm']=='native')/statistics.median(v[k] for v in group if v['arm']=='candidate') for k in summary})
    first={k:cycles[0][k]<1/1.2 for k in summary}
    require(stop==all(first.values()),'Frozen first-cycle slowdown rule differs')
    return dict(summary=summary,per_cycle_native_over_candidate=cycles,early_stop_more_than20pct_slower=stop,all_cycles_gain=not stop and all(v>1 for c in cycles for v in c.values()) and all(v['native_over_candidate']>1 for v in summary.values()))


def proof(path,rows):
    # Small selected-only proof. Full output equality was counted by the sealed
    # GPU worker; CPU independently checks all retained row bytes and finiteness.
    with path.open('rb') as f:
        length=struct.unpack('<Q',f.read(8))[0];require(0<length<65536,'Bounded selected proof header');header=json.loads(f.read(length));payload=f.read()
    names={'scores','mask','dP','expected_FW','expected_BW','native_FW','native_BW','candidate_FW','candidate_BW'}
    require(set(header)==names,'Exact selected operand/output set required')
    tensors={};ranges=[]
    for name,value in header.items():
        shape=[len(rows),7436] if name=='mask' else [8,len(rows),7436];start,end=value['data_offsets']
        require(value['dtype']=='BF16' and value['shape']==shape and end-start==math.prod(shape)*2 and 0<=start<end<=len(payload),'Selected BF16 shape/offset changed')
        data=payload[start:end];require(all(bits&0x7f80!=0x7f80 for bits, in struct.iter_unpack('<H',data)),'Nonfinite retained BF16 proof')
        ranges.append((start,end));tensors[name]=data
    require(sorted(ranges)[0][0]==0 and sorted(ranges)[-1][1]==len(payload) and all(a[1]==b[0] for a,b in zip(sorted(ranges),sorted(ranges)[1:])),'Selected proof overlaps/holes/trailing bytes')
    for operation in ('FW','BW'):require(tensors['native_'+operation]==tensors['candidate_'+operation]==tensors['expected_'+operation],'Independent selected original semantic bytes differ')
    return dict(tensors=len(tensors),selected_rows=rows,all_selected_original_semantic_BF16_bytes_exact=True,all_selected_proof_finite=True)


def analyze(job,expected):
    manifest,launch,receipt=[read(job/n) for n in ('job.json','launch.json','receipt.json')]
    require(job.name==manifest['label']==receipt['label']==LABEL and sha(job/'job.json')==launch['job_sha256']==expected['manifest_sha256'],'Exact actual queued manifest required')
    require(manifest['kind']=='diagnostic' and manifest['diagnostic_timing'] is True and manifest['dispatch_allowed'] is True and manifest['automatic_promotion'] is False,'One diagnostic admission only')
    require(manifest['gpus']==launch['gpus']==receipt['gpus']==[5] and manifest['cpu_threads']==manifest['worker_threads']==1 and manifest['max_ram_gib']==8 and manifest['timeout_seconds']==120 and manifest['max_gpu_memory_mib']=={'5':8192},'Original resource caps differ')
    require(receipt['reason']=='completed' and receipt['exit_code']==0 and receipt['timed_out'] is False and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=120,'Original strict GPU receipt failed')
    require(manifest['source_sha256']==launch['source_sha256'] and len(launch['cores'])==1 and launch['uuids']==[UUID] and launch['environment']['CUDA_VISIBLE_DEVICES']==UUID,'Actual source/CPU/GPU routing differs')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):require(launch['environment'][k]=='1','Native one-thread environment differs')
    command=[expected['python'],expected['worker'],'--run','--plan',str(GPU_PLAN),'--output','{output}']
    require(manifest['command']==command and launch['command']==receipt['command']==[v.replace('{output}',str(job/'worker')) for v in command] and manifest['decision']==launch['decision']==receipt['decision'],'Exact operation argv/decision required')
    for path in manifest['source_sha256']:archived(job,manifest,path)
    require(manifest['source_sha256'][str(GPU_PLAN)]==expected['GPU_plan_sha256'],'Root exact GPU plan digest required')
    plan=read(archived(job,manifest,GPU_PLAN));prepared=read(archived(job,manifest,PREP))
    require(manifest['source_sha256'][str(PREP)]==expected['preparation_sha256'] and manifest['source_sha256'][expected['worker']]==expected['worker_sha256'],'Frozen preparation/worker arithmetic contract required')
    require(set(plan)-set(prepared)=={'root_source_admission'} and plan['dispatch_admitted'] is True and plan['default_off'] is False,'Only exact root GPU admission metadata may be appended')
    for k,v in prepared.items():
        if k not in ('dispatch_admitted','default_off','source_sha256','candidate_library','compile_receipt','fixture'):require(plan[k]==v,'Protected prospective source/protocol changed: '+k)
    require(all(plan['source_sha256'].get(k)==v for k,v in prepared['source_sha256'].items()) and plan['fixture']['path']==prepared['fixture']['path'] and len(plan['fixture']['sha256'])==64,'Original input/source closure required')
    require(manifest['source_sha256']=={**plan['source_sha256'],str(GPU_PLAN):expected['GPU_plan_sha256']},'Exact all-source manifest closure required')
    for pin in (plan['native_library'],plan['candidate_library'],plan['compile_receipt'],plan['fixture'],plan['fixture_metadata'],plan['root_source_admission']):require(manifest['source_sha256'][pin['path']]==pin['sha256'],'Artifact absent from actual archive closure')
    compiled=read(archived(job,manifest,plan['compile_receipt']['path']))
    require(compiled['status']=='CPU_SM120_COMPILE_COMPLETED' and compiled['compiled_library']==plan['candidate_library'] and compiled['CUDA_arch_list']=='12.0' and compiled['NVCC_math_flags']==['-O3','-lineinfo'] and compiled['CUDA_context_initialized'] is False and compiled['GPU_calls']==0 and 0<compiled['wall_seconds']<=180 and compiled['peak_RSS_bytes']<=6*2**30 and len(compiled['CPU_affinity'])==2,'Exact bounded CPU compiled library required')
    for name in ('fused_forward','recompute_vjp'):
        value=compiled['compiled_kernel_resources'][name];require(0<value['registers']<=64 and value['stack_bytes']==value['local_bytes']==0 and value['static_shared_bytes']<=1024,'One-block/no-spill compiled admission required')
    dump_pin=compiled['resource_dump'];require(manifest['source_sha256'][dump_pin['path']]==dump_pin['sha256'],'Actual compiled resource dump must be archived')
    dump=archived(job,manifest,dump_pin['path']).read_text();require(set(re.findall(r'arch = (sm_\d+)',dump))=={'sm_120'},'Explicit SM120 only compiled binary resources')
    for name in ('fused_forward','recompute_vjp'):
        match=re.search(r'Function [^\n]*'+name+r'[^\n]*:\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',dump)
        require(match is not None and dict(zip(('registers','stack_bytes','static_shared_bytes','local_bytes'),map(int,match.groups())))==compiled['compiled_kernel_resources'][name],'Compiled resource metadata must reproduce actual cuobjdump bytes')
    for path,digest in compiled['source_sha256'].items():require(manifest['source_sha256'][path]==digest,'Actual compiled arithmetic/header dependencies differ')
    result=read(job/'worker/operation.json');resources=result['resources']
    require(result['schema']=='e2b_softmax_resource_operation_v1' and result['status']=='EXACT_ROW_SCHEDULING_SCREEN_COMPLETED' and result['plan_sha256']==expected['GPU_plan_sha256'] and result['source_sha256']==plan['source_sha256'] and result['tokens']==7436 and result['heads']==8,'Exact retained operation result required')
    for k in ('native_library','candidate_library','compile_receipt','fixture','fixture_metadata'):require(result[k]==plan[k],'Executed operand/library witness differs')
    require(resources['CPU_affinity']==launch['cores'] and resources['torch_threads']==resources['torch_interop_threads']==1 and resources['visible_UUID']==UUID and resources['GPU_capability']==[12,0] and resources['current_compute_owners']==[launch['pid']] and resources['math_flags']==dict(allow_tf32=False,allow_bf16_reduced_precision_reduction=False,allow_fp16_reduced_precision_reduction=False),'Actual numerical/math/owner routing differs')
    require(0<result['wall_seconds']<=min(90,receipt['wall_seconds']) and resources['peak_allocated_GPU_bytes']<=7.5*2**30 and resources['peak_reserved_GPU_bytes']<=8*2**30 and resources['peak_RSS_bytes']<=8*2**30,'Original worker/allocator/RSS caps required')
    require(all(result[k] is False for k in ('training_qualified','quality_qualified','performance_qualified','automatic_promotion')) and result['eligible_for_operation_timing'] is True,'No training/quality/performance promotion')
    numerical=result['native_vs_candidate_numerical'];require(set(numerical)=={'FW','BW'},'Both complete forward and backward required')
    for value in numerical.values():
        require(value['full_elements']==8*7436*7436 and value['mismatched_raw_BF16_elements']==0 and value['full_BF16_bytes_exact'] and value['native_finite'] and value['candidate_finite'] and value['selected_native_equals_expected_bytes'] and value['selected_candidate_equals_expected_bytes'] and value['selected_rows']==plan['selected_rows'],'Unchanged row arithmetic full-byte/finite/semantic gate failed')
    proof_path=job/'worker/selected-rows.safetensors';require(result['proof']['path']==str(proof_path) and sha(proof_path)==result['proof']['sha256'],'Exact retained selected proof required')
    proven=proof(proof_path,plan['selected_rows']);require(set(result['timing'])=={'FW','BW'},'Both complete APIs timed only after numerical checks')
    times={k:blocks(v) for k,v in result['timing'].items()}
    return dict(schema='e2b_softmax_resource_readout_v1',status='ONE_RETAINED_SM120_ROW_SCHEDULING_DIAGNOSTIC_ADMITTED',job=str(job),GPU_plan_sha256=expected['GPU_plan_sha256'],manifest_sha256=expected['manifest_sha256'],receipt=receipt,compiled_kernel_resources=compiled['compiled_kernel_resources'],native_library=plan['native_library'],candidate_library=plan['candidate_library'],fixture=plan['fixture'],numerical=numerical,selected_proof=proven,complete_API_timing=times,both_APIs_consistent_diagnostic_gain=all(v['all_cycles_gain'] for v in times.values()),scope=plan['scope'],training_qualified=False,quality_qualified=False,performance_qualified=False,physical_limit_qualified=False,automatic_promotion=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--job',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0,"result_reads":0}');return
    began=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    def alarm(signum,frame):raise TimeoutError('Original110s CPU readout bound exceeded')
    signal.signal(signal.SIGALRM,alarm);signal.setitimer(signal.ITIMER_REAL,110)
    require(args.plan.resolve()==CPU_ADMITTED and args.job.resolve()==ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL and not args.output.exists() and len(os.sched_getaffinity(0))==2,'Exact root CPU plan/job/new output/two cores required')
    plan=read(args.plan);prep=read(CPU_PREP);require(plan['dispatch_admitted'] is True and plan['default_off'] is False and set(plan)-set(prep)=={'root_source_admission'},'Explicit root CPU readout admission required')
    for k,v in prep.items():
        if k not in ('dispatch_admitted','default_off','source_sha256','expected'):require(plan[k]==v,'Frozen CPU prespec changed')
    require(all(plan['source_sha256'].get(k)==v for k,v in prep['source_sha256'].items()),'Frozen CPU source closure differs')
    for k,v in prep['expected'].items():
        if k not in ('manifest_sha256','GPU_plan_sha256'):require(plan['expected'][k]==v,'Frozen actual CPU binding differs')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'CPU source pin changed')
    require(sha(plan['root_source_admission']['path'])==plan['root_source_admission']['sha256'],'CPU root review pin changed')
    result=analyze(args.job.resolve(),plan['expected']);result.update(CPU_wall_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_imports=0,GPU_calls=0)
    require(result['CPU_wall_seconds']<=110 and result['CPU_peak_RSS_bytes']<=2*2**30,'Strict CPU parser resources exceeded')
    with args.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status=result['status'],CPU_wall_seconds=result['CPU_wall_seconds'],CPU_peak_RSS_bytes=result['CPU_peak_RSS_bytes'])))


if __name__=='__main__':main()
