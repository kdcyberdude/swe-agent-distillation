"""Default-off bounded stdlib causal raw-profile reader; one rank per invocation."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

from e2b_pointer_profile_readout_v2_resume_20261008 import trace_events,intervals_union,sha,read,require
from e2b_sft_critical_path_profile_v2_resume_20261008 import HERE,ROOT,PREP,ADMITTED,PROFILE_RANKS,CLASSES,plan_contract,fork_source

CPU_PREP=HERE/'e2b-sft-critical-path-profile-readout-resume-20261008-preparation-v3.json'
CPU_ADMITTED=HERE/'e2b-sft-critical-path-profile-readout-resume-20261008-admitted-plan-v3.json'
MANIFEST=HERE/'e2b-sft-critical-path-profile-resume-20261008-manifest-v3.json'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_critical_path_profile_resume_20261008_v3'
COVERAGE=.95
TRAJECTORY=('global_loss_contribution','gradient_sha256','adapter_grad_norm','nonzero_lora_a_gradient_count','optimizer_step',
    'input_tokens','target_tokens','batch_index','batch_sha256','useful_model_training_flops_estimate')


def pinned(value):
    require(set(value)=={'path','sha256'} and sha(value['path'])==value['sha256'],'Pinned source/admission changed')
    return read(value['path'])


def launch_contract(job,launch,receipt,plan):
    command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',
        str(HERE/'e2b_sft_critical_path_profile_v2_resume_20261008.py'),'--run','--plan',str(ADMITTED),'--output','{output}']
    expanded=[s.replace('{output}',str(JOB/'worker')) for s in command]
    require(job['command']==command and launch['command']==receipt['command']==expanded
        and job['label']==receipt['label']==JOB.name,'Exact full-six diagnostic argv/label')
    require(job['kind']=='diagnostic' and job['diagnostic_timing'] is True and job['dispatch_allowed'] is True
        and job['environment']=={} and job['gpus']==launch['gpus']==receipt['gpus']==list(range(6)),'Exclusive diagnostic scope')
    for key,value in plan['resources'].items():require(job[key]==value,'Prepared resource cap differs: '+key)
    require(launch['uuids']==plan['uuids'] and launch['environment']['CUDA_VISIBLE_DEVICES'].split(',')==plan['uuids']
        and len(launch['cores'])==26 and len(set(launch['cores']))==26,'Actual GPU UUID/CPU allocation')
    require(receipt['reason']=='completed' and receipt['exit_code']==0 and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=180,'Original full-six cost/resource receipt failed')


def trajectory_contract(result,reference,plan):
    require(result['workload']=='SFT' and result['model']=='e2b' and result['world_size']==6 and result['precision']=='BF16'
        and result['trajectory'] is True and result['full_adapter_export'] is False and result['profiled_repetition']==1
        and result['diagnostic_timing'] is True and result['campaign_mutations']==0
        and result['source_sha256']==plan['source_sha256'][plan['sft_worker']]
        and result['uuids']==plan['uuids'] and result['inputs_sha256']==reference['inputs_sha256']
        and 'heldout_quality' not in result,'Original SFT/objective/diagnostic result identity')
    for field in ('attention','softmax','activation_storage','assignment','checkpoint_cache','lora_rank','lora_alpha','example_order','model_config_sha256'):
        require(result[field]==reference[field],'Original selected objective/configuration: '+field)
    require([r['rank'] for r in result['per_rank']]==list(range(6)) and len(result['aggregate'])==1,'All-six one-update result coverage')
    exact=[]
    for rank,report in enumerate(result['per_rank']):
        require(report['initial_adapter_sha256']==reference['per_rank'][rank]['initial_adapter_sha256']
            and report['parameter_names']==reference['per_rank'][rank]['parameter_names'] and len(report['rows'])==2,
            'Same initial adapter/all trainable names/two rows')
        for rep,row in enumerate(report['rows']):
            old=reference['per_rank'][rank]['rows'][rep]
            require(row['repetition']==rep and row['warmup'] is (rep==0)
                and row['profiled'] is (rep==1 and rank in PROFILE_RANKS),'Actual warmup/profile schedule')
            require(all(row[field]==old[field] for field in TRAJECTORY),'Original loss/full-gradient/work row differs')
            exact.append(dict(rank=rank,repetition=rep,loss=row['global_loss_contribution'],gradient_sha256=row['gradient_sha256']))
    return exact


def lease_contract(value,rank_PID,launch,gpu,binding):
    require(value['schema']=='e2b_queue_ancestor_lease_witness_v1' and value['launch_PID']==launch['pid']
        and value['boot_id']==launch['boot_id'] and value['rank_PID']==rank_PID and rank_PID>0
        and value['job_sha256']==launch['job_sha256'] and value['launch_sha256']==sha(JOB/'launch.json')
        and value['plan_sha256']==binding['admitted_plan']['sha256'] and value['entry_sha256']==gpu['entry']['sha256']
        and value['source_closure_exact'] is True and value['conflict_probes_blocked']==7
        and value['duplicate_lease_acquisition'] is False, 'Exact source-bound queue ancestor lease witness')
    from gpu_queue import LAB,UUIDS
    wanted={str(LAB/'lease.lock'):'READ',**{str(LAB/'gpu-leases'/f'{UUIDS[i]}.lock'):'WRITE' for i in range(6)}}
    require(set(value['lease_descriptors'])==set(wanted)
        and all(record['mode']==wanted[path] and record['fd']>=0 and record['inode']>0
            and 'FLOCK' in record['lock'].split() and wanted[path] in record['lock'].split()
            for path,record in value['lease_descriptors'].items()), 'All exact ancestor LAB/UUID lock modes')
    chain=value['ancestry'];owners=[row for row in chain if row['pid']==launch['pid']]
    require(chain and chain[0]['pid']==value['rank_PID'] and len(owners)==1
        and owners[0]['start_ticks']==value['launch_start_ticks']
        and chain[0]['ppid']==launch['pid'] and chain[0]['pgrp']==chain[0]['session']==value['rank_PID']
        and owners[0]['pgrp']==owners[0]['session']==launch['pid']
        and all(a['ppid']==b['pid'] for a,b in zip(chain,chain[1:])), 'Actual rank-to-launch ancestry witness')
    interpreter=Path(launch['command'][0]).open().readline().strip()[2:]
    require(value['launch_argv']==[interpreter,*launch['command']], 'Exact live queued torchrun interpreter argv witness')


def admit(path,rank):
    require(Path(path).resolve()==CPU_ADMITTED and rank in PROFILE_RANKS,'Exact prospective reader/rank')
    plan,cpu=pinned(dict(path=str(path),sha256=sha(path))),read(CPU_PREP)
    require(cpu['default_off'] is True and cpu['dispatch_admitted'] is False and plan['default_off'] is False
        and plan['dispatch_admitted'] is True and set(plan)-set(cpu)=={'root_source_admission'},'Exact CPU source admission')
    for key,value in cpu.items():
        if key not in ('default_off','dispatch_admitted','source_sha256','operation'):
            require(plan[key]==value,'Frozen prospective CPU policy: '+key)
    require(cpu['operation'] is None and all(plan['source_sha256'].get(k)==v for k,v in cpu['source_sha256'].items()),'Prepared CPU source closure')
    for name,digest in plan['source_sha256'].items():require(sha(name)==digest,'CPU source changed: '+name)
    pinned(plan['root_source_admission'])
    binding=plan['operation']
    require(set(binding)=={'preparation','admitted_plan','manifest','job'}
        and binding['preparation']==dict(path=str(PREP),sha256=sha(PREP))
        and binding['admitted_plan']['path']==str(ADMITTED) and binding['manifest']['path']==str(MANIFEST)
        and binding['job']==str(JOB),'Exact full-six GPU operation binding')
    gpu=pinned(binding['admitted_plan']);manifest=pinned(binding['manifest']);plan_contract(read(PREP),gpu)
    job,launch,receipt=[read(JOB/name) for name in ('job.json','launch.json','receipt.json')]
    require(job==manifest and sha(JOB/'job.json')==launch['job_sha256']==binding['manifest']['sha256'],'Exact actual manifest')
    expected={**gpu['source_sha256'],str(PREP):binding['preparation']['sha256'],str(ADMITTED):binding['admitted_plan']['sha256']}
    require(job['source_sha256']==launch['source_sha256']==expected,'Actual imported source/archive closure')
    for digest in set(expected.values()):require(sha(JOB/'sources'/digest)==digest,'Archived source changed')
    for name,digest in expected.items():require(sha(name)==digest,'Current frozen source changed: '+name)
    launch_contract(job,launch,receipt,gpu)
    result=read(JOB/'worker/result.json');reference=pinned(gpu['first2rows_reference'])
    rows=trajectory_contract(result,reference,gpu);runtimes=[]
    for actual_rank in range(6):
        value=read(JOB/f'worker/critical-profile-runtime-rank{actual_rank}.json');runtimes.append(value)
        require(value['schema']=='e2b_sft_critical_path_profile_runtime_v1' and value['rank']==actual_rank and value['world_size']==6
            and value['completed'] is True and value['error'] is None and value['plan_sha256']==binding['admitted_plan']['sha256']
            and value['entry_sha256']==gpu['entry']['sha256'] and value['original_SFT_source_sha256']==gpu['source_sha256'][gpu['sft_worker']]
            and value['executed_source_fork_sha256']==gpu['executed_source_fork_sha256'] and value['original_SFT_delegations']==1,
            'Actual all-six source fork/completion identity')
        require(value['profile_ranks']==list(PROFILE_RANKS) and value['profiled'] is (actual_rank in PROFILE_RANKS)
            and value['profile_repetition']==1 and value['record_shapes'] is False and value['with_stack'] is False
            and value['FunctionEvent_decoding'] is False and value['key_averages_table'] is False
            and value['observer_tensor_clones']==value['observer_retained_tensor_references']==0
            and value['original_methods_restored'] is True and value['loader_methods_restored'] is True
            and value['NCCL_closed'] is True and value['CPU_affinity']==launch['cores'] and value['torch_threads']==4,
            'Original observer/affinity/lifecycle/source semantics')
        require(value['UUID'].removeprefix('GPU-').lower()==gpu['uuids'][actual_rank].removeprefix('GPU-').lower()
            and value['capability']==([12,0] if actual_rank in (0,1,5) else [8,9]) and 0<value['wall_seconds']<=170
            and 0<value['peak_RSS_bytes']<=208*2**30
            and 0<value['peak_reserved_GPU_bytes']<=gpu['resources']['max_gpu_memory_mib'][str(actual_rank)]*2**20,
            'Actual per-board identity/cost/allocator bounds')
        lease_contract(value['lease_provenance'],value['pid'],launch,gpu,binding)
        for label,file in (('softmax','softmax-forward-runtime'),('norm','fused-norm-runtime'),('composition','compact-pointer-runtime'),('compact','compact-runtime'),('pointer','pointer-product-runtime')):
            witness=read(JOB/f'worker/{file}-rank{actual_rank}.json')
            require(witness['rank']==actual_rank and witness['completed'] is True and witness['plan_sha256']==binding['admitted_plan']['sha256'],
                'Original selected wrapper completion: '+label)
    source=fork_source(Path(gpu['sft_worker']).read_text())
    require(hashlib.sha256(source.encode()).hexdigest()==gpu['executed_source_fork_sha256'],'Exact current instrumentation fork')
    trace=JOB/f'worker/rank{rank}.trace.json';companion=JOB/f'worker/rank{rank}.critical-modules.json'
    require(trace.stat().st_size<=512*2**20 and companion.stat().st_size<=2**20,'Original per-rank artifact bounds')
    require(sum((JOB/f'worker/rank{r}.trace.json').stat().st_size for r in PROFILE_RANKS)<=2**30,'Total complete raw trace bound')
    return gpu,receipt,rows,runtimes,trace,read(companion),sha(companion)


def compact_events(events,host_pid):
    cpu=[];kernels=[];runtime=[];flows=[];copies=[];counts=Counter()
    for row in events:
        category=row.get('cat','');counts[category]+=1
        if category=='fwdbwd' and row.get('ph') in ('s','f'):
            require(type(row.get('id')) is int and math.isfinite(row['ts']),'Bounded explicit autograd flow metadata')
            flows.append(dict(id=row['id'],ph=row['ph'],pid=row['pid'],thread=row['tid'],ts=row['ts']))
        elif row.get('ph')=='X' and category in ('cpu_op','user_annotation','kernel','cuda_runtime','cuda_driver','gpu_memcpy','gpu_memset'):
            require(math.isfinite(row['ts']) and math.isfinite(row['dur']) and row['dur']>=0,'Finite raw interval')
            args=row.get('args',{});event=dict(index=len(cpu),name=row['name'],category=category,pid=row['pid'],thread=row['tid'],
                start=row['ts'],end=row['ts']+row['dur'],duration=row['dur'],external=args.get('External id'),sequence=args.get('Sequence number'),
                fwd_thread=args.get('Fwd thread id'),correlation=args.get('correlation'),device=args.get('device'),stream=args.get('stream'))
            if category in ('cpu_op','user_annotation'):
                require(row['pid']==host_pid,'Unexpected host process in sealed rank trace');cpu.append(event)
            elif category in ('cuda_runtime','cuda_driver'):
                require(row['pid']==host_pid,'Unexpected CUDA launch host process');runtime.append(event)
            elif category=='kernel':kernels.append(event)
            else:copies.append(event)
        require(len(cpu)+len(kernels)+len(runtime)+len(flows)+len(copies)<=500000,'Bounded retained-event registry')
    return cpu,kernels,runtime,flows,copies,dict(counts)


def nearest(parent_candidates,child):
    valid=[p for p in parent_candidates if p['pid']==child['pid'] and p['thread']==child['thread']
        and p['start']<=child['start'] and p['end']>=child['end']]
    if not valid:return None
    smallest=min(p['duration'] for p in valid);best=[p for p in valid if p['duration']==smallest]
    return best[0] if len(best)==1 else None


def containment_map(cpu,parents):
    bythread=defaultdict(list);result={}
    for event in cpu:bythread[(event['pid'],event['thread'])].append(event)
    parent_threads=defaultdict(list)
    for p in parents:parent_threads[(p['pid'],p['thread'])].append(p)
    for key,events in bythread.items():
        candidates=sorted(parent_threads[key],key=lambda x:(x['start'],-x['end']));active=[];cursor=0
        for event in sorted(events,key=lambda x:(x['start'],-x['end'])):
            while cursor<len(candidates) and candidates[cursor]['start']<=event['start']:
                active.append(candidates[cursor]);cursor+=1
            active=[p for p in active if p['end']>=event['start']]
            result[event['index']]=nearest(active,event)
    return result


def flow_bindings(cpu,flows):
    starts=defaultdict(list);byflow=defaultdict(list);bound={};reasons=Counter();pairs=[]
    for event in cpu:
        if event['category']=='cpu_op':starts[(event['pid'],event['thread'],event['start'])].append(event)
    for flow in flows:byflow[(flow['pid'],flow['id'])].append(flow)
    for key,endpoints in byflow.items():
        a=[p for p in endpoints if p['ph']=='s'];b=[p for p in endpoints if p['ph']=='f']
        if len(a)!=1 or len(b)!=1:reasons['missing_or_ambiguous_flow_endpoints']+=1;continue
        source=starts[(a[0]['pid'],a[0]['thread'],a[0]['ts'])];sink=starts[(b[0]['pid'],b[0]['thread'],b[0]['ts'])]
        matches=[(s,t) for s in source for t in sink if type(s['sequence']) is int and s['sequence']>=0
            and t['sequence']==s['sequence'] and s['fwd_thread']==0 and type(t['fwd_thread']) is int and t['fwd_thread']>0
            and 'Backward' in t['name'] and a[0]['ts']<=b[0]['ts']]
        if len(matches)!=1:reasons['missing_or_ambiguous_sequence_correlated_CPU_endpoints']+=1;continue
        source,sink=matches[0]
        if sink['index'] in bound:reasons['multiple_flows_for_same_backward_CPU_event']+=1;bound[sink['index']]=None;continue
        bound[sink['index']]=source
        pairs.append(dict(flow_id=key[1],host_PID=key[0],forward_CPU_index=source['index'],backward_CPU_index=sink['index'],
            sequence=source['sequence'],forward_OS_thread=source['thread'],backward_OS_thread=sink['thread'],backward_logical_fwd_thread=sink['fwd_thread']))
    return {k:v for k,v in bound.items() if v is not None},dict(reasons),pairs


def causal_profile(cpu,kernels,runtime,flows,companion):
    calls=companion['module_calls'];require(len(calls)<=4096 and [c['ordinal'] for c in calls]==list(range(len(calls))), 'Bounded unique module calls')
    require(companion['tensor_values_captured']==companion['tensor_references_retained']==0 and companion['original_methods_restored'] is True,
        'Scalar-only restored module observer')
    for call in calls:
        require(call['rank']==companion['rank'] and call['rank'] in PROFILE_RANKS and call['repetition']==1
            and call['source_phase'] in ('forward','backward') and call['module_class'] in CLASSES
            and type(call['grad_enabled']) is bool and call['label']==f"E2B/critical/rank{call['rank']}/update1/{call['source_phase']}/call{call['ordinal']}/{call['module_name']}/{call['module_class']}",
            'Actual unique source phase/class/module label')
        require(all(isinstance(v,(bool,int,float)) for v in call['properties'].values()),'Only scalar static module properties')
        for value in call['input_metadata']:
            require(len(value['shape'])==len(value['stride']) and all(type(n) is int and n>=0 for n in value['shape']+value['stride'])
                and isinstance(value['dtype'],str) and isinstance(value['device'],str),'Scalar input shape/stride/type metadata')
    call_by_label={c['label']:c for c in calls};require(len(call_by_label)==len(calls),'Unique module call labels')
    scope_events=[e for e in cpu if e['name'] in call_by_label];scope_counts=Counter(e['name'] for e in scope_events)
    require(set(scope_counts)==set(call_by_label) and all(v==1 for v in scope_counts.values()),'Every scalar module scope appears once in raw trace')
    direct=containment_map(cpu,scope_events)
    bound,flow_reasons,pairs=flow_bindings(cpu,flows)
    backward=containment_map(cpu,[e for e in cpu if e['index'] in bound])
    cpu_ids=defaultdict(list);launches=defaultdict(list)
    for e in cpu:
        if e['external'] is not None:cpu_ids[e['external']].append(e)
    for e in runtime:
        if e['correlation'] is not None:launches[e['correlation']].append(e)
    total=sum(k['duration'] for k in kernels);strict=verified=0.;groups={};unknown=Counter();unknown_us=defaultdict(float)
    for kernel in kernels:
        reason=None;source=None;route=None;host=None
        hosts=cpu_ids[kernel['external']]
        if len(hosts)!=1:reason='missing_or_ambiguous_External_ID_CPU_event'
        else:
            host=hosts[0];launch=launches[kernel['correlation']]
            if len(launch)!=1 or launch[0]['pid']!=host['pid'] or launch[0]['external']!=kernel['external']:
                reason='missing_or_ambiguous_same_host_runtime_correlation'
            else:
                ancestor=direct[host['index']]
                if ancestor is not None:source=call_by_label[ancestor['name']];route='same_thread_module';strict+=kernel['duration']
                else:
                    parent=backward[host['index']]
                    forward=bound.get(parent['index']) if parent is not None else None
                    ancestor=direct.get(forward['index']) if forward is not None else None
                    if ancestor is not None:source=call_by_label[ancestor['name']];route='verified_autograd_flow'
                    else:reason='no_unique_direct_module_or_flow_forward_module'
        if source is None:
            unknown[reason]+=1;unknown_us[reason]+=kernel['duration'];continue
        verified+=kernel['duration'];phase='autograd_backward' if route=='verified_autograd_flow' else ('checkpoint_forward_replay' if source['source_phase']=='backward' else 'forward')
        key=(source['module_class'],source['module_name'],phase,route,kernel['name'],host['name'])
        if key not in groups:groups[key]=dict(module_class=key[0],module_name=key[1],phase=phase,route=route,kernel_name=key[4],host_operator=key[5],
            count=0,CUDA_duration_us=0.,host_CPU_duration_us=0.,module_properties=source['properties'],module_input_metadata=source['input_metadata'])
        row=groups[key];row['count']+=1;row['CUDA_duration_us']+=kernel['duration'];row['host_CPU_duration_us']+=host['duration']
    # A CPU event may launch many kernels; summed host durations above are explicitly nonexclusive.
    return dict(coverage=dict(denominator='All raw CUDA kernel duration, including unknown/ambiguous and NCCL',target=COVERAGE,
        old_strict_same_thread_fraction=strict/total if total else 0.,old_strict_same_thread_gate_pass=bool(total and strict/total>=COVERAGE),
        verified_direct_or_autograd_flow_fraction=verified/total if total else 0.,verified_alternative_gate_pass=bool(total and verified/total>=COVERAGE),
        temporal_only_promotion=False),groups=sorted(groups.values(),key=lambda x:-x['CUDA_duration_us']),
        unknown_kernel_counts=dict(unknown),unknown_kernel_duration_us=dict(unknown_us),autograd_flow_pairs=len(pairs),
        flow_unassigned_reasons=flow_reasons,flow_binding_samples=pairs[:32],
        GPU=dict(kernel_count=len(kernels),kernel_duration_sum_us=total,kernel_union_us=intervals_union([(k['start'],k['end']) for k in kernels]),
            NCCL_name_diagnostic_count=sum('nccl' in k['name'].lower() for k in kernels),
            NCCL_name_diagnostic_duration_us=sum(k['duration'] for k in kernels if 'nccl' in k['name'].lower())),
        CPU_launch_and_wait_diagnostics=[dict(name=name,count=sum(e['name']==name for e in runtime),duration_sum_us=sum(e['duration'] for e in runtime if e['name']==name))
            for name in sorted({e['name'] for e in runtime})],
        limits=['GPU kernel durations and CPU event durations overlap; group host durations count one event again when it launches multiple kernels.',
            'NCCL-name time is a diagnostic executed-kernel interval, not proven exposed waiting or PCIe wire time.',
            'Module operand dtype/shape is separate from unknown internal operator dtype/shape; record_shapes is intentionally false.',
            'One-rank timestamp domain is used. No cross-rank clock alignment or exact useful-gradient critical-rank/gain claim.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--rank',type=int,choices=PROFILE_RANKS);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0,"payload_reads":0}');return
    require(not args.output.exists() and len(os.sched_getaffinity(0))==1 and not os.environ.get('CUDA_VISIBLE_DEVICES'),'Append-only CPU1/noGPU readout')
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Original110s reader bound')));signal.setitimer(signal.ITIMER_REAL,110)
    gpu,receipt,rows,runtimes,trace,companion,companion_sha=admit(args.plan,args.rank)
    require(companion['schema']=='e2b_sft_critical_module_calls_v1' and companion['rank']==args.rank
        and companion['pid']==runtimes[args.rank]['pid'],'Actual scalar observer host identity')
    cpu,kernels,runtime,flows,copies,counts=compact_events(trace_events(trace),companion['pid'])
    profile=causal_profile(cpu,kernels,runtime,flows,companion)
    result=dict(schema='e2b_sft_critical_path_causal_profile_readout_v1',status='SOURCE_AND_TRAJECTORY_ADMITTED_CAUSAL_PROFILE_ANALYZED',
        rank=args.rank,physical_GPU=args.rank,GPU_receipt=receipt,all12_loss_full_gradient_rows_exact=rows,
        all6_runtime_source_and_closed_guards_pass=True,trace_sha256=sha(trace),module_companion_sha256=companion_sha,
        raw_event_counts=counts,profile=profile,memorycopies_and_memsets=dict(count=len(copies),duration_sum_us=sum(c['duration'] for c in copies),
            union_us=intervals_union([(c['start'],c['end']) for c in copies])),controlled_training_throughput=False,quality_claim=False,
        DRAM_bandwidth_claim=False,PCIe_bandwidth_claim=False,hardware_limit=False,automatic_promotion=False,
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_imports=0,GPU_calls=0))
    require(result['CPU_resources']['seconds']<=110 and result['CPU_resources']['peak_RSS_bytes']<=2*2**30,'Original CPU resource/cost bound')
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(result['status'])


if __name__=='__main__':main()
