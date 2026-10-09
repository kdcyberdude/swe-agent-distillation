"""Default-off stdlib raw complete-autograd profile admission and diagnostics."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
from e2b_gelu_product_autograd_profile_resume_20261008 import CASES, PROFILE, BUDGET, UUID
from e2b_pointer_profile_readout_v2_resume_20261008 import trace_events, intervals_union

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
WORKER=HERE/'e2b_gelu_product_autograd_profile_resume_20261008.py'


def require(ok,reason):
    if not ok: raise ValueError(reason)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):digest.update(chunk)
    return digest.hexdigest()


def unique(pairs):
    require(len(set(k for k,_ in pairs))==len(pairs),'Duplicate JSON key')
    return dict(pairs)


def read(path):return json.loads(Path(path).read_text(),object_pairs_hook=unique)


def pin(value):
    require(sha(value['path'])==value['sha256'],'Pinned file differs')
    return read(value['path'])


def admit(plan):
    binding=plan['operation'];require(binding is not None,'Root actual operation binding required')
    manifest=pin(binding['manifest']);executed=pin(binding['admitted_plan']);prep=pin(binding['preparation'])
    job=Path(binding['job']);launch=read(job/'launch.json');receipt=read(job/'receipt.json')
    require(read(job/'job.json')==manifest and sha(job/'job.json')==binding['manifest']['sha256']==launch['job_sha256'],
        'Actual manifest bytes differ')
    require(manifest['label']==job.name==receipt['label']==plan['expected_job_label'],'Job labels differ')
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(WORKER),'--plan',binding['admitted_plan']['path'],
        '--output','{output}','--run']
    require(manifest['command']==command and launch['command']==receipt['command']==
        [v.replace('{output}',str(job/'worker')) for v in command],'Exact execution argv differs')
    require(manifest['kind']=='diagnostic' and manifest['diagnostic_timing'] is True and manifest['environment']=={}
        and manifest['gpus']==launch['gpus']==receipt['gpus']==[1] and launch['uuids']==[UUID]
        and launch['environment']['CUDA_VISIBLE_DEVICES']==UUID
        and len(launch['cores'])==len(set(launch['cores']))==1,'Actual device/CPU/diagnostic routing differs')
    require(manifest['cpu_threads']==manifest['worker_threads']==1 and manifest['max_ram_gib']==8
        and manifest['timeout_seconds']==180 and manifest['max_gpu_memory_mib']=={'1':4096},'Actual limits differ')
    require(receipt['reason']=='completed' and receipt['exit_code']==0 and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=180,'GPU receipt failed')
    require(executed['schema']=='e2b_gelu_product_autograd_profile_plan_v1' and executed['dispatch_admitted'] is True
        and executed['default_off'] is False and prep['dispatch_admitted'] is False and prep['default_off'] is True,
        'Root dispatch/default-off gates differ')
    for name,value in prep.items():
        if name not in ('dispatch_admitted','default_off','source_sha256','admitted_plan_path'):
            require(executed[name]==value,'Protected preparation changed: '+name)
    require({n:v for n,v in executed.items() if n not in prep}==binding['root_metadata'],
        'Exact root metadata differs')
    expected_sources={**prep['source_sha256'],binding['preparation']['path']:binding['preparation']['sha256'],
        **binding['root_sources']}
    require(executed['source_sha256']==expected_sources and manifest['source_sha256']==launch['source_sha256']==
        {**expected_sources,binding['admitted_plan']['path']:binding['admitted_plan']['sha256']},'Exact source closure differs')
    require(executed['admitted_plan_path']==binding['admitted_plan']['path'] and executed['cases']==CASES
        and executed['profile']==PROFILE and executed['budget']==BUDGET and executed['current_boot']==launch['boot_id'],
        'Executed geometry/profile/budget/epoch differs')
    for path,digest in manifest['source_sha256'].items():
        require(sha(job/'sources'/digest)==digest,'Actual archived source differs')
    require(read(job/'worker/executed-plan.json')==executed,'Actual worker plan differs')
    runtime=read(job/'worker/autograd-profile.json')
    require(runtime['schema']=='e2b_gelu_product_autograd_profile_runtime_v1' and runtime['completed'] is True
        and runtime['plan_sha256']==binding['admitted_plan']['sha256'] and runtime['worker_sha256']==expected_sources[str(WORKER)]
        and runtime['physical_GPU']==1 and runtime['UUID']==UUID and runtime['capability']==[12,0]
        and runtime['CPU_affinity']==launch['cores'] and runtime['boot_id']==launch['boot_id']
        and runtime['torch_threads']==runtime['torch_interop_threads']==1
        and runtime['Torch_commit']=='cf30153c4c131c8164ee7798e5022d810682e2cb'
        and 0<runtime['worker_wall_seconds']<=170 and 0<runtime['peak_RSS_bytes']<=8*2**30,'Actual runtime identity/cost differs')
    lab=ROOT/'grpo_workstation_lab/orchestration'
    lease_paths={str(lab/'lease.lock'),str(lab/'gpu-leases'/(UUID+'.lock'))}
    require(len(runtime['inherited_leases'])==len(set(runtime['inherited_leases']))==2
        and set(runtime['lease_FD_paths'].values())==lease_paths
        and set(runtime['lease_FD_paths'])=={str(v) for v in runtime['inherited_leases']},'Actual inherited lease FD paths differ')
    require(runtime['fresh_leaf_objects'] is True and runtime['input_operand_clones_per_API']==0
        and runtime['profiling_timings_diagnostic_only'] is True
        and all(runtime[n] is False for n in ('native_backward_arithmetic_changed','saved_hooks_inside_profile',
            'FunctionEvent_decoding','key_averages_table','actual_wide_model_inputs_captured','full_model_checkpoint_cause_proven',
            'performance_qualified','quality_qualified','automatic_promotion','hardware_limit_proven')),'Profile scope claim differs')
    require([(s['case'],s['tokens'],s['repeat_width']) for s in runtime['stages']]==[tuple(c) for c in CASES],
        'Actual case coverage differs')
    accuracy=pin(executed['autograd_accuracy']);expected={s['case']:s for s in accuracy['stages'] if s['physical_GPU']==1}
    capture=pin(executed['capture_admission']);require(executed['fixture']['sha256']==capture['fixture']['file_sha256'],'Fixture binding differs')
    for stage in runtime['stages']:
        case=stage['case'];require(stage['shape']==expected[case]['shape']
            and stage['synthetic_feature_duplication']==(stage['repeat_width']==2),'Actual represented case differs')
        for arm in ('native','candidate'):
            require(stage['output_gradient_hashes'][arm]=={n:expected[case]['proof']['tensors'][arm+'.'+n]['payload_sha256']
                for n in ('Z','gG','gU')},'Current output/local-gradient bytes differ from qualified GPU1 reference')
            observation=stage['saved_tensor_observation'][arm]
            require(observation['identity_hooks'] is True and observation['inside_profile'] is False
                and observation['pack_calls']==len(observation['pack_metadata']) and observation['unpack_calls']>0,
                'Untimed saved metadata observation differs')
        require(stage['case']!='captured_narrow' or stage['input_hashes']==
            {n:capture['fixture']['tensors'][n]['payload_sha256'] for n in ('G','U','gZ')},'Actual narrow operands differ')
        require(0<stage['peak_allocator_reserved_bytes']<=3.5*2**30,'Allocator cap failed')
    for name,entry in runtime['JIT_artifacts'].items():
        path=job/'worker'/name;require(not path.is_symlink() and path.stat().st_size==entry['bytes']
            and sha(path)==entry['sha256'],'Fresh JIT artifact differs')
    require(any(n.endswith('.ptx') and '.target sm_120a' in (job/'worker'/n).read_text()
        for n in runtime['JIT_artifacts']) and any(n.endswith('.cubin') for n in runtime['JIT_artifacts']),
        'Actual SM120 JIT PTX/cubin missing')
    return job,executed,runtime,receipt


def assess_trace(events,blocks):
    """Join kernels only through unique same-thread host launch correlation."""
    scopes={};cpu=[];launches=[];kernels=[]
    for event in events:
        if event.get('ph')!='X':continue
        start,duration=event.get('ts'),event.get('dur')
        require(type(start) in (int,float) and type(duration) in (int,float)
            and math.isfinite(start) and math.isfinite(duration) and duration>=0,'Invalid raw event duration')
        small={'name':event['name'],'cat':event.get('cat',''),'pid':event['pid'],'tid':event['tid'],
            'ts':start,'end':start+duration,'dur':duration,'args':event.get('args',{})}
        cats=set(small['cat'].split(','))
        if small['name'].startswith('GELU/BLOCK/'):
            require(small['name'] not in scopes,'Duplicate block scope');scopes[small['name']]=small
        if 'cpu_op' in cats:cpu.append(small)
        if cats.intersection({'cuda_runtime','cuda_driver'}) and 'LaunchKernel' in small['name']:launches.append(small)
        if 'kernel' in cats:kernels.append(small)
    require(set(scopes)=={b['label'] for b in blocks},'Raw block scope coverage differs')
    def enclosing(event):
        return [label for label,scope in scopes.items() if event['pid']==scope['pid'] and event['tid']==scope['tid']
            and scope['ts']<=event['ts'] and event['end']<=scope['end']]
    by_correlation={}
    for launch in launches:
        labels=enclosing(launch);key=launch['args'].get('correlation')
        if len(labels)==1 and key is not None:by_correlation.setdefault(key,[]).append(labels[0])
    grouped={label:{'CPU_ops':{},'kernel_names':{},'kernel_intervals':[],'CUDA_launch_calls':0,
        'CUDA_launch_host_us':0.} for label in scopes};unknown=[]
    for launch in launches:
        labels=enclosing(launch)
        if len(labels)==1:
            row=grouped[labels[0]];row['CUDA_launch_calls']+=1;row['CUDA_launch_host_us']+=launch['dur']
    for event in cpu:
        labels=enclosing(event)
        if len(labels)==1:
            current=grouped[labels[0]]['CPU_ops'].setdefault(event['name'],{'calls':0,'inclusive_us':0.})
            current['calls']+=1;current['inclusive_us']+=event['dur']
    for kernel in kernels:
        labels=by_correlation.get(kernel['args'].get('correlation'),[])
        if len(labels)==1:
            row=grouped[labels[0]];current=row['kernel_names'].setdefault(kernel['name'],{'calls':0,'sum_us':0.})
            current['calls']+=1;current['sum_us']+=kernel['dur'];row['kernel_intervals'].append((kernel['ts'],kernel['end']))
        else:unknown.append({'name':kernel['name'],'duration_us':kernel['dur'],'correlation':kernel['args'].get('correlation'),
            'reason':'missing_or_ambiguous_unique_same_thread_block_launch'})
    for label,row in grouped.items():
        row['kernel_union_us']=intervals_union(row.pop('kernel_intervals'))
        row['CPU_scope_us']=scopes[label]['dur']
        row['inclusive_CPU_sums_are_not_nonoverlap_wall']=True
    total=math.fsum(k['dur'] for k in kernels);unmatched=math.fsum(k['duration_us'] for k in unknown)
    require(total>0,'No raw CUDA kernels recorded')
    coverage=(total-unmatched)/total
    return {'blocks':grouped,'all_raw_kernel_sum_us':total,'unassigned_kernel_sum_us':unmatched,
        'unassigned_kernels':unknown,'unique_block_kernel_duration_coverage':coverage,
        'source_attribution_gate_pass':coverage>=.95,'unmatched_or_ambiguous_assigned':False}


def analyze(plan):
    job,executed,runtime,receipt=admit(plan);stages=[]
    for stage in runtime['stages']:
        blocks=stage['blocks'];require([(b['cycle'],b['block'],b['arm'],b['calls']) for b in blocks]
            ==[(c,i,a,4) for c in range(2) for i,a in enumerate(('native','candidate','candidate','native'))],
            'Frozen2-cycle4-call ABBA coverage differs')
        require(all(type(b[k]) in (int,float) and math.isfinite(b[k]) and b[k]>0 for b in blocks
            for k in ('synchronized_wall_seconds','CUDA_event_ms')),'Invalid diagnostic block time')
        trace=stage['trace'];path=job/'worker'/(stage['case']+'.trace.json')
        require(trace['path']==str(path) and 0<path.stat().st_size==trace['bytes']<=128*2**20
            and sha(path)==trace['sha256'],'Actual raw trace pin/bound differs')
        assessment=assess_trace(trace_events(path),blocks)
        summaries={arm:{'calls':16,'total_synchronized_wall_seconds':math.fsum(b['synchronized_wall_seconds']
            for b in blocks if b['arm']==arm),'total_CUDA_event_ms':math.fsum(b['CUDA_event_ms']
            for b in blocks if b['arm']==arm)} for arm in ('native','candidate')}
        stages.append({'case':stage['case'],'shape':stage['shape'],'instrumented_ABBA_summaries':summaries,
            'source_launch_diagnostics':assessment,'untimed_identity_saved_tensor_metadata':stage['saved_tensor_observation'],
            'synthetic_wide_input':stage['repeat_width']==2,'raw_trace':trace})
    return {'schema':'e2b_gelu_product_autograd_profile_readout_v1','status':'BOUNDED_COMPLETE_AUTOGRAD_PROFILE_RETAINED',
        'job':str(job),'GPU_receipt':receipt,'stages':stages,'all_output_local_gradient_reference_hashes_match':True,
        'all_source_attribution_coverage_gates_pass':all(s['source_launch_diagnostics']['source_attribution_gate_pass'] for s in stages),
        'profile_timings_diagnostic_only':True,'controlled_speed_gain_qualified':False,'full_SFT_slowdown_cause_proven':False,
        'checkpoint_recompute_included':False,'actual_wide_model_input_captured':False,'training_quality_qualified':False,
        'automatic_promotion':False,'hardware_limit_proven':False,'original_forward_and_fullSFT_evidence':
            {'forward_timing':executed['forward_timing'],'full_SFT_readout':executed['full_SFT_readout']}}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_admitted':False,'framework_imports':0,'GPU_calls':0,'payload_reads':0}));return
    require(args.plan and args.output,'Declare admitted reader plan/output');plan=read(args.plan)
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False and sha(__file__)==plan['reader_sha256'],
        'Explicit source-pinned CPU admission required')
    require(len(os.sched_getaffinity(0))<=2,'At most2 inherited CPU cores')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Reader source changed')
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU120s')));signal.alarm(120)
    result=analyze(plan);result['CPU']={'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'affinity':sorted(os.sched_getaffinity(0)),
        'framework_imports':0,'GPU_calls':0}
    require(result['CPU']['wall_seconds']<=120 and result['CPU']['peak_RSS_bytes']<=2*2**30,'CPU budget exceeded')
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    signal.alarm(0);print(json.dumps({'status':result['status']}))


if __name__=='__main__':main()
