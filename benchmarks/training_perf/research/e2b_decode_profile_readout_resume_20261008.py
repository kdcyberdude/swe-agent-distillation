"""Source-pinned actor-only observer readout; all timings remain diagnostic."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time
from e2b_decode_profile_resume_20261008 import ROOT,HERE,UUID,ARMS,BUDGET,PROFILER_CONFIG,profile_config,trace_inventory
from e2b_batched_sampler_observer_resume_20261008 import validate_committed
from e2b_chat_capture_v1 import parse_chat

WORKER=HERE/'e2b_decode_profile_resume_20261008.py'


def require(ok,reason):
    if not ok:raise ValueError(reason)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(1<<20),b''):h.update(data)
    return h.hexdigest()


def unique(rows):
    require(len(set(k for k,_ in rows))==len(rows),'Duplicate JSON key');return dict(rows)


def read(path):return json.loads(Path(path).read_text(),object_pairs_hook=unique)


def pin(value):
    require(sha(value['path'])==value['sha256'],'Source/evidence pin changed');return read(value['path'])


def admitted(plan):
    b=plan['operation'];require(b is not None,'Actual root operation binding required')
    manifest=pin(b['manifest']);executed=pin(b['admitted_plan']);prep=pin(b['preparation'])
    job=Path(b['job']);launch=read(job/'launch.json');receipt=read(job/'receipt.json')
    require(read(job/'job.json')==manifest and sha(job/'job.json')==b['manifest']['sha256']==launch['job_sha256']
        and manifest['label']==job.name==receipt['label']==plan['expected_job_label'],'Actual manifest/label differs')
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(WORKER),'--plan',b['admitted_plan']['path'],'--output','{output}','--run']
    require(manifest['command']==command and launch['command']==receipt['command']==
        [v.replace('{output}',str(job/'worker')) for v in command],'Executed argv differs')
    require(manifest['kind']=='diagnostic' and manifest['diagnostic_timing'] is True and manifest['environment']=={}
        and manifest['gpus']==launch['gpus']==receipt['gpus']==[0] and launch['uuids']==[UUID]
        and launch['environment']['CUDA_VISIBLE_DEVICES']==UUID and len(launch['cores'])==len(set(launch['cores']))==5,
        'Actor-only GPU/CPU/env routing differs')
    require(manifest['cpu_threads']==5 and manifest['worker_threads']==4 and manifest['max_ram_gib']==50
        and manifest['timeout_seconds']==240 and manifest['max_gpu_memory_mib']=={'0':30720},'Actual resourcecaps differ')
    require(receipt['reason']=='completed' and receipt['exit_code'] in (0,1) and not receipt['timed_out']
        and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=240,'Actor-only receipt/cost failed')
    require(executed['dispatch_admitted'] is True and executed['default_off'] is False
        and prep['dispatch_admitted'] is False and prep['default_off'] is True,'Explicit root admission missing')
    for name,value in prep.items():
        if name not in ('dispatch_admitted','default_off','source_sha256','admitted_plan_path'):
            require(executed[name]==value,'Protected observer preparation changed: '+name)
    require({n:v for n,v in executed.items() if n not in prep}==b['root_metadata'],'Exact root metadata differs')
    sources={**prep['source_sha256'],b['preparation']['path']:b['preparation']['sha256'],**b['root_sources']}
    require(executed['source_sha256']==sources and manifest['source_sha256']==launch['source_sha256']==
        {**sources,b['admitted_plan']['path']:b['admitted_plan']['sha256']},'Exact archived source closure differs')
    for digest in set(manifest['source_sha256'].values()):require(sha(job/'sources'/digest)==digest,'Actual archivedsource differs')
    require(executed['admitted_plan_path']==b['admitted_plan']['path'] and executed['budget']==BUDGET
        and executed['arms']==ARMS and read(job/'worker/executed-plan.json')==executed,'Actual executedcontract differs')
    runtime=read(job/'worker/observer-actor-screen.json')
    require(runtime['schema']=='e2b_decode_profile_runtime_v1' and runtime['plan_sha256']==b['admitted_plan']['sha256']
        and runtime['entry_sha256']==sources[str(WORKER)] and runtime['physical_GPU']==0 and runtime['UUID']==UUID
        and runtime['allocated_cores']==launch['cores'] and runtime['actor_cores']==launch['cores'][:4]
        and runtime['parent_cores']==launch['cores'][4:] and runtime['boot_id']==launch['boot_id']
        and 0<runtime['worker_wall_seconds']<=230,'Actual runtime/identity/workerbudget differs')
    lab=ROOT/'grpo_workstation_lab/orchestration'
    require(len(runtime['inherited_leases'])==len(set(runtime['inherited_leases']))==2 and
        set(runtime['lease_FD_paths'].values())=={str(lab/'lease.lock'),str(lab/'gpu-leases'/(UUID+'.lock'))},'Actual inheritedleasepaths differ')
    require(runtime['peak_resources']['aggregate_RSS_bytes']<=50*2**30
        and runtime['peak_resources']['GPU0_added_MiB']<=30000 and runtime['optimizer_updates']==0
        and all(runtime[n] is False for n in ('sampling_arithmetic_changed','learner_launched','real_episode_or_grader_launched',
            'performance_qualified','whole_cycle_qualified','quality_qualified','automatic_promotion')),'Actual resource/scope differs')
    owned={p['pid'] for p in runtime['stopped_owned_processes']}
    require(runtime['actor_PID'] in owned and not any(o['pid'] in owned for o in runtime['final_snapshot']['gpus']['0']['owners']),
        'Owned actor finalGPU cleanup not complete')
    if runtime['status']=='ONE_ARM_DECODE_PROFILE_REPLAY_RETAINED':
        from e2b_cycle_runtime_witness_v1 import check_realized
        head=json.loads(read(job/'worker/realized-head.json')['response_utf8'])['results'][0];check_realized(head)
        require(head['CUDA_VISIBLE_DEVICES']==UUID and head['worker_pid']>0
            and sources[head['processor_source']]==head['processor_source_sha256'],'Actual realizedhead/source differs')
        resident=json.loads(read(job/'worker/resident-adapter.json')['response_utf8'])['results'][0]
        packet=pin(executed['original_eight_request_packet'])
        require(resident['worker_pid']==head['worker_pid'] and resident['actual_adapter_bytes_loaded'] is True
            and resident['actual_nonzero_B_bytes_loaded'] is True and resident['unused_slices_and_padding_zero'] is True
            and resident['adapter_projection_count']==50 and resident['adapter_sha256']==packet['identity']['adapter_sha256'],
            'Actual originalresident nonzero adapterbytes differ')
    return job,executed,runtime,receipt


def assess_witness(witness):
    validate_committed(witness)
    allsteps=witness['steps']+witness['discarded_prefill_steps']
    require(witness['all_passed'] is True and allsteps,'No complete observed neutral calls')
    for s in allsteps:
        require(s['passed'] is True and s['full_vocab_logits_byte_equal'] is True
            and s['requested_and_effective_neutral'] is True and s['vocabulary_size']==262144
            and s['density_basis']=='e2b_observed_neutral_distribution_v2' and s['sampling_logprob']==s['raw_model_logprob'],
            'Original full vocabulary/neutral/rawq checks failed')
        p=s['actual_penalty_branch'];require(p['called'] is True and p['no_penalties'] is True
            and p['returned_same_tensor'] is True and p['before_sha256']==p['after_sha256'],'Actual penaltybranch hash check failed')
        hashes=[s['raw_FP32_logits_sha256'],s['actual_TopKTopP_input_sha256'],p['before_sha256'],p['after_sha256']]
        require(all(isinstance(h,str) and len(h)==64 and all(c in '0123456789abcdef' for c in h) for h in hashes)
            and hashes[0]==hashes[1],'All four independent fullpayload hash fields required')
        if witness['observer_arm']=='batched':
            h=s['observer_host_work'];require(type(h['callback_wall_seconds']) in (int,float)
                and math.isfinite(h['callback_wall_seconds']) and h['callback_wall_seconds']>=0
                and h['full_vocab_D2H_rows']==4 and h['full_vocab_D2H_bytes']==4*2**20 and h['scalar_D2H_bytes']==16
                and h['explicit_stream_waits']==1 and h['immutable_penalty_snapshots']==2
                and h['hashes_are_independent_full_payloads'] is True,'Batched actual operationledger differs')
    return {'committed_actions':len(witness['steps']),'discarded_prefill_calls':len(witness['discarded_prefill_steps']),
        'all_actual_sampled_calls':len(allsteps),'all_original_neutral_fullhash_and_localq_checks_pass':True,
        'logical_full_vocab_D2H_bytes':len(allsteps)*4*2**20,
        'batched_callback_wall_seconds':math.fsum(s['observer_host_work']['callback_wall_seconds'] for s in allsteps)
            if witness['observer_arm']=='batched' else None}


def trace_summary(trace):
    events=trace['traceEvents'];groups={};shapes={};annotations=[];intervals=[];copies=[]
    for event in events:
        category=event.get('cat');duration=event.get('dur');name=event.get('name','')
        if category in ('kernel','gpu_memcpy','gpu_memset','cpu_op','user_annotation') and duration is not None:
            require(type(duration) in (int,float) and math.isfinite(duration) and duration>=0
                and type(event.get('ts')) in (int,float) and math.isfinite(event['ts']),'Finite raw event durations required')
        if category=='kernel':
            group=groups.setdefault(name,{'name':name,'count':0,'sum_duration_us':0.})
            group['count']+=1;group['sum_duration_us']+=duration;intervals.append((event['ts'],event['ts']+duration))
        if category=='cpu_op':
            dims=event.get('args',{}).get('Input Dims');key=json.dumps([name,dims],sort_keys=True,separators=(',',':'))
            group=shapes.setdefault(key,{'name':name,'Input_Dims':dims,'count':0,'inclusive_duration_us':0.})
            group['count']+=1;group['inclusive_duration_us']+=duration
        if category=='user_annotation':annotations.append({'name':name,'duration_us':duration})
        if category in ('gpu_memcpy','gpu_memset'):copies.append({'name':name,'category':category,'duration_us':duration,'args':event.get('args',{})})
    union=0.;last=None
    for left,right in sorted(intervals):
        if last is None or left>last:union+=right-left
        else:union+=max(0.,right-last)
        last=max(last if last is not None else right,right)
    return {'kernel_groups':sorted(groups.values(),key=lambda g:(-g['sum_duration_us'],g['name'])),
        'kernel_duration_sum_us':math.fsum(g['sum_duration_us'] for g in groups.values()),'kernel_interval_union_us':union,
        'actual_CPU_Input_Dims_groups':sorted(shapes.values(),key=lambda g:(-g['inclusive_duration_us'],g['name'],str(g['Input_Dims']))),
        'worker_annotations':annotations,'GPU_copy_and_memset_events':copies,
        'M1_decode_shapes_assumed':False,'CPU_inclusive_times_overlap':True,'kernel_sums_may_overlap':True,
        'physical_GPU':0,'hardware_limit_claim':False,'wholecycle_or_training_gain_claim':False}


def analyze(plan):
    job,executed,runtime,receipt=admitted(plan)
    result={'schema':'e2b_decode_profile_independent_readout_v1','job':str(job),'GPU_receipt':receipt,
        'status':'PARTIAL_ACTOR_ONLY_FAILURE_RETAINED','error':runtime.get('error'),'arms':[],
        'performance_qualified':False,'whole_cycle_qualified':False,'quality_qualified':False,'automatic_promotion':False,
        'old8step120s_failure_retained':executed['actual_eight_request_readout'],'original_onpolicy_failure_retained':True,
        'scope':'One original observer sameboundactor decode profile. No task/tool/grader/K6/update/freshrestore or controlledspeed gain.'}
    if runtime['status']!='ONE_ARM_DECODE_PROFILE_REPLAY_RETAINED':return result
    require(receipt['exit_code']==0 and [a['arm'] for a in runtime['arms']]==ARMS,'Complete originalarm/exit0 required')
    packet=pin(executed['original_eight_request_packet']);prompt=json.loads(read(job/'worker/tokenize.json')['response_utf8'])['tokens']
    witnesses=[]
    for arm,record in zip(ARMS,runtime['arms']):
        reset=read(job/'worker'/(arm+'.prefix-reset.json'));require(reset['HTTP_status']==200
            and json.loads(reset['response_utf8'])['success'] is True,'Publicquietreset failed')
        http=read(job/'worker'/(arm+'.http.json'));body=json.loads(http['request_utf8']);response=json.loads(http['response_utf8'])
        require(body['max_tokens']==512 and body['seed']==packet['seeds'][0] and body['model']==packet['identity']['actor_alias']
            and http['HTTP_status']==200 and record['request_wall_seconds']==http['request_wall_seconds']
            and type(http['request_wall_seconds']) in (int,float) and 0<http['request_wall_seconds']<=60,'Actual replayrequest differs')
        sampler=job/'worker'/(arm+'.sampler.json');terminal=Path(record['terminal_path'])
        require(record['sampler_path']==str(sampler) and sha(sampler)==record['sampler_sha256']
            and terminal.parent==job/'worker/engine-terminals' and sha(terminal)==record['terminal_sha256'],'Actual sampler/terminal pins differ')
        witness=json.loads(read(sampler)['response_utf8'])['results'][0];require(witness['observer_arm']==arm,'Actual observerarm differs')
        metrics=assess_witness(witness);actual_prompt,ids,q=parse_chat(body,response,read(terminal))
        require(actual_prompt==prompt and [s['sampled_token_id'] for s in witness['steps']]==record['token_ids']==ids
            and [s['sampling_logprob'] for s in witness['steps']]==record['raw_q']==q,'Actual completeHTTP/q/action alignment differs')
        witnesses.append(witness)
        result['arms'].append({'arm':arm,**metrics,'HTTP_wall_seconds_diagnostic':http['request_wall_seconds'],
            'terminal_pin':{'path':str(terminal),'sha256':record['terminal_sha256']}})
    head=json.loads(read(job/'worker/realized-head.json')['response_utf8'])['results'][0]
    require(executed['profiler_config']==PROFILER_CONFIG and runtime['profiler_config']==profile_config(job/'worker'),
        'Actual installed profiler configuration differs')
    argv=runtime['actor_argv'];require(argv.count('--profiler-config')==1 and
        json.loads(argv[argv.index('--profiler-config')+1])==profile_config(job/'worker'),'Actual profiler CLI differs')
    for filename,args in [('profile-start.json',[True,'E2B_SMALL_GRPO_DECODE']),('profile-stop.json',[False])]:
        rpc=read(job/'worker'/filename);require(rpc['method']=='profile' and rpc['args']==args and rpc['HTTP_status']==200
            and json.loads(rpc['response_utf8'])['results']==[None],'Actual installed worker profile RPC differs')
    inventory=trace_inventory(job/'worker',head['worker_pid']);require(inventory==runtime['trace_inventory'],'Actual raw trace inventory differs')
    earned=pin(executed['earned_observer_readout']);require(earned['status']=='THREE_ARM_ACTUAL_OBSERVER_CHECKS_ADMITTED'
        and all(earned[k] is True for k in ('committed_token_ids_exact_across_arms','committed_q_exact_across_arms',
            'represented_raw_vocab_rows_exact_across_arms')),'Earned observer qualification differs')
    baseline_pin=executed['earned_original_sampler']
    require(baseline_pin['path']==str(Path(earned['job'])/'worker/original.sampler.json'),'Earned original sampler route differs')
    baseline=json.loads(pin(baseline_pin)['response_utf8'])['results'][0]
    assess_witness(baseline);current=witnesses[0]
    same_ids=[s['sampled_token_id'] for s in current['steps']]==[s['sampled_token_id'] for s in baseline['steps']]
    same_q=[s['sampling_logprob'] for s in current['steps']]==[s['sampling_logprob'] for s in baseline['steps']]
    same_rows=[s['raw_FP32_logits_sha256'] for s in current['steps']]==[s['raw_FP32_logits_sha256'] for s in baseline['steps']]
    result.update(status='ONE_ARM_ORIGINAL_DECODE_PROFILE_CHECKS_ADMITTED',trace_inventory=inventory,
        profile=trace_summary(read(inventory['path'])),committed_token_ids_exact_to_earned_original=same_ids,
        committed_q_exact_to_earned_original=same_q,represented_raw_vocab_rows_exact_to_earned_original=same_rows,
        whole_recipe_speed_gain_inferred=False,future_fullcycle_candidate_automatic=False,
        timing_limitations='Installed Torch profiling withshape retention affectsdecode; concurrenthost/services and oneprofiled arm are diagnostic only. Delay8/max16 never prove M1 dimensions; report actual CPU InputDims.')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path)
    p.add_argument('--output',type=Path);args=p.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_admitted':False,'framework_imports':0,'GPU_calls':0,'payload_reads':0}));return
    require(args.plan and args.output,'Declare admitted CPUplan/output');plan=read(args.plan)
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False and plan['reader_sha256']==sha(__file__)
        and len(os.sched_getaffinity(0))<=2,'Explicit sourcepinned boundedCPU admission required')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Reader source changed')
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU120s')));signal.alarm(120)
    result=analyze(plan);result['CPU']={'seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'cores':sorted(os.sched_getaffinity(0)),'framework_imports':0,'GPU_calls':0}
    require(result['CPU']['seconds']<=120 and result['CPU']['peak_RSS_bytes']<=2*2**30,'CPU resourcebudget failed')
    with args.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    signal.alarm(0);print(json.dumps({'status':result['status']}))


if __name__=='__main__':main()
