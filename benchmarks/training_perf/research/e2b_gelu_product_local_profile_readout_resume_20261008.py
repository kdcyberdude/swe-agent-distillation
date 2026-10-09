"""Default-off source-bound world1 MLP/SAC profile diagnostics, stdlib only."""
import argparse
from bisect import bisect_right
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

from e2b_pointer_profile_readout_v2_resume_20261008 import trace_events,intervals_union,sha,require,read

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREP=HERE/'e2b-gelu-product-local-profile-readout-resume-20261008-preparation-v1.json'
ADMITTED=HERE/'e2b-gelu-product-local-profile-readout-resume-20261008-admitted-plan-v2.json'
UUID='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
TARGETS={'aten::gelu','aten::gelu_backward','aten::mul','aten::clone','aten::contiguous','aten::copy_','aten::_to_copy'}


def pin(spec):
    require(set(spec)=={'path','sha256'} and sha(spec['path'])==spec['sha256'],'Pinned source contract changed')
    return read(spec['path'])


def admit(spec,arm):
    contract=spec['arms'][arm];prepared=pin(contract['preparation']);manifest=pin(contract['manifest'])
    plan=pin(contract['admitted_plan']);jobpath=Path(contract['job'])
    job,launch,receipt=[read(jobpath/name) for name in ('job.json','launch.json','receipt.json')]
    require(job==manifest and launch['job_sha256']==sha(jobpath/'job.json')
        and launch['source_sha256']==job['source_sha256'],'Exact local dispatch/archive identity failed')
    require(set(plan)-set(prepared)=={'root_source_admission'} and plan['dispatch_admitted'] is True and plan['default_off'] is False,
        'Only root source admission allowed on protected profile plan')
    for key,value in prepared.items():
        if key not in ('source_sha256','dispatch_admitted','default_off'):require(plan[key]==value,'Protected local profile field changed: '+key)
    require(all(plan['source_sha256'].get(name)==digest for name,digest in prepared['source_sha256'].items()),'Missing prepared source closure')
    require(job['source_sha256']==dict(plan['source_sha256'],**{contract['admitted_plan']['path']:contract['admitted_plan']['sha256']}),
        'Exact actual imported source closure required')
    for name,digest in job['source_sha256'].items():
        require(sha(jobpath/'sources'/digest)==digest and sha(name)==digest,'Archived/current source changed: '+name)
    pin(plan['root_source_admission'])
    actual=[part.replace('{output}',str(jobpath/'worker')) for part in job['command']]
    expected=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=1','--',
        str(HERE/'e2b_gelu_product_local_profile_resume_20261008.py'),'--run','--plan',contract['admitted_plan']['path'],
        '--output','{output}','--gelu-arm',arm]
    require(job['command']==expected and launch['command']==receipt['command']==actual,'Exact local torchrun argv/explicit separator required')
    require(job['kind']=='diagnostic' and job['diagnostic_timing'] is True and job['gpus']==launch['gpus']==receipt['gpus']==[1]
        and launch['uuids']==[UUID] and job['cpu_threads']==job['worker_threads']==1 and job['max_ram_gib']==48
        and job['timeout_seconds']==240 and job['max_gpu_memory_mib']=={'1':30000} and job['environment']=={}
        and job['dispatch_allowed'] is True,'Local one-GPU resource/scope mismatch')
    require(receipt['exit_code']==0 and receipt['reason']=='completed' and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=240,'Strict local receipt gate failed')
    out=jobpath/'worker';runtime=read(out/'gelu-product-local-profile-runtime.json');result=read(out/'result.json')
    require(runtime['schema']=='e2b_gelu_product_local_model_profile_runtime_v1' and runtime['completed'] is True
        and runtime['error'] is None and runtime['arm']==arm and runtime['rank']==0 and runtime['world_size']==1
        and runtime['physical_GPU']==1 and runtime['UUID']==UUID and runtime['capability']==[12,0]
        and runtime['plan_sha256']==contract['admitted_plan']['sha256'] and runtime['entry_sha256']==plan['entry']['sha256'],
        'Actual local observer/device/plan/entry identity failed')
    require(runtime['original_SFT_delegations']==1 and runtime['profile_repetition']==1 and runtime['warmup_repetition']==0
        and runtime['original_examples_per_update']==6 and runtime['actual_microbatch_size']==1
        and runtime['original_loss_weight']=='world1/global_target_tokens; six original B1 examples sequentially per update'
        and runtime['distributed_initialized'] is False and runtime['original_SAC_policy_unchanged'] is True
        and runtime['observer_tensor_clones']==runtime['observer_retained_tensor_references']==0
        and runtime['FunctionEvent_decoding'] is False and runtime['key_averages_table'] is False
        and runtime['with_stack'] is False and runtime['record_shapes'] is False and runtime['original_methods_restored'] is True,
        'Actual original local math/SAC/passive observer/closure guards failed')
    require(len(runtime['CPU_affinity'])==1 and runtime['torch_threads']==runtime['torch_interop_threads']==1
        and 0<runtime['wall_seconds']<=180 and 0<runtime['peak_RSS_bytes']<=48*2**30
        and 0<runtime['peak_allocator_reserved_bytes']<=28*2**30,'Actual local worker cap failed')
    forks=runtime['source_main_forks']
    require(set(forks)=={plan['compact_wrapper'],plan['pointer_wrapper'],plan['sft_worker']},'Exactly three declared private main forks required')
    for path,kind in [(plan['compact_wrapper'],'compact'),(plan['pointer_wrapper'],'pointer'),(plan['sft_worker'],'sft')]:
        require(forks[path]['kind']==kind and forks[path]['original_source_sha256']==plan['source_sha256'][path]
            and forks[path]['executed_main_AST_sha256']==plan['executed_main_AST_sha256'][kind],'Actual private main AST/source changed')
    require(result['workload']=='SFT' and result['world_size']==1 and result['uuids']==[UUID] and result['model']=='e2b'
        and result['profiled_repetition']==1 and result['diagnostic_timing'] is True and result['trajectory'] is True
        and result['assignment']=='original' and result['checkpoint_cache']=='mlp_window_capacity'
        and result['softmax']=='window_pointer_av_4090' and result['inputs_sha256']==plan['source_sha256'][str(ROOT/'benchmarks/results/training_perf/inputs/sft_e2b_8k_varying_v1.json')]
        and len(result['per_rank'])==1 and len(result['per_rank'][0]['rows'])==2 and 'heldout_quality' not in result,
        'Original local objective/profile/result binding failed')
    properties=runtime['module_properties'];labels={item['label']:item['intermediate_size'] for item in properties}
    require(len(properties)==len(labels)==35 and set(labels.values())=={6144,12288}
        and all(item['hidden_size']==1536 for item in properties),'Actual35 narrow/wide MLP property registry failed')
    companion=read(out/'rank0.source-attribution.json')
    require(companion['schema']=='e2b_pointer_raw_source_attribution_v2' and companion['raw_chrome_trace']=='rank0.trace.json'
        and companion['tensor_values_captured']==companion['tensor_references_retained_by_observer']==0
        and companion['FunctionEvent_decoding'] is False and companion['key_averages_table'] is False and companion['export_stacks'] is False,
        'Scalar-only companion schema failed')
    calls=companion['module_calls'];require(0<len(calls)<=4096 and [c['ordinal'] for c in calls]==list(range(len(calls))),'Bounded original module call order failed')
    for call in calls:
        require(call['label'] in labels and type(call['grad_enabled']) is bool and call['input_metadata'],'Unknown module/call metadata')
        for item in call['input_metadata']:
            require(len(item['shape'])==3 and item['shape'][0]==1 and 0<item['shape'][1]<=8192 and item['shape'][2]==1536
                and item['dtype']=='torch.bfloat16' and item['device']=='cuda:0','Actual B1 retained model MLP input domain differs')
    require(all(runtime[key] is False for key in ('fullsix_gradient_equivalence_claim','quality_admission','performance_qualified','automatic_promotion')),
        'Diagnostic cannot acquire training/quality/performance admission')
    return out,runtime,companion,labels,dict(receipt_sha256=sha(jobpath/'receipt.json'),runtime_sha256=sha(out/'gelu-product-local-profile-runtime.json'),
        plan_sha256=contract['admitted_plan']['sha256'],manifest_sha256=contract['manifest']['sha256'],source_closure_count=len(job['source_sha256']),
        local_trajectory_rows=[{k:row[k] for k in ('repetition','gradient_sha256')} for row in result['per_rank'][0]['rows']])


class IntervalIndex:
    def __init__(self,rows):
        self.rows=defaultdict(list);self.starts={};self.prefix={}
        for row in rows:self.rows[(row['pid'],row['thread'])].append(row)
        for key,values in self.rows.items():
            values.sort(key=lambda r:(r['start'],r['end']));self.starts[key]=[r['start'] for r in values]
            maximum=-math.inf;prefix=[]
            for row in values:maximum=max(maximum,row['end']);prefix.append(maximum)
            self.prefix[key]=prefix
    def containing(self,row,same_thread=True):
        results=[];keys=[(row['pid'],row['thread'])] if same_thread else [key for key in self.rows if key[0]==row['pid']]
        for key in keys:
            values=self.rows.get(key,[]);starts=self.starts.get(key,[]);prefix=self.prefix.get(key,[])
            index=bisect_right(starts,row['start'])-1
            while index>=0 and prefix[index]>=row['end']:
                parent=values[index]
                if parent['start']<=row['start'] and parent['end']>=row['end'] and parent['id']!=row['id']:results.append(parent)
                index-=1
        return results


def nearest(rows):
    if not rows:return None,'missing'
    smallest=min(row['duration'] for row in rows);candidates=[row for row in rows if row['duration']==smallest]
    return (candidates[0],'unique') if len(candidates)==1 else (None,'ambiguous')


def compact(events):
    cpu=[];host=[];gpu=[]
    for identifier,row in enumerate(events):
        if row.get('ph')!='X':continue
        categories=set(row.get('cat','').split(','))
        if not categories.intersection({'cpu_op','user_annotation','cuda_runtime','cuda_driver','kernel','gpu_memcpy','gpu_memset'}):continue
        args=row.get('args',{});start=row['ts'];duration=row['dur']
        require(math.isfinite(start) and math.isfinite(duration) and duration>=0,'Invalid raw microsecond interval')
        value=dict(id=identifier,name=row['name'],cat=row.get('cat',''),pid=row['pid'],thread=row['tid'],start=start,end=start+duration,duration=duration,
            external=args.get('External id'),correlation=args.get('correlation'),sequence=args.get('Sequence number'),fwd_thread=args.get('Fwd thread id'),
            input_shapes=args.get('Input Dims'),input_types=args.get('Input type'),input_strides=args.get('Input Strides'))
        if categories.intersection({'kernel','gpu_memcpy','gpu_memset'}):value.update(device=args.get('device'),stream=args.get('stream'));gpu.append(value)
        elif categories.intersection({'cuda_runtime','cuda_driver'}):host.append(value)
        else:cpu.append(value)
        require(len(cpu)<=500000 and len(host)<=500000 and len(gpu)<=500000,'Bounded retained event registry exceeded')
    return cpu,host,gpu


def analyze(cpu,host,gpu,companion,labels):
    modules=[row for row in cpu if row['name'] in labels];custom=[row for row in cpu if row['name'].startswith('E2B/GELU/custom_')]
    phases=[row for row in cpu if row['name'] in ('SFT/forward','SFT/backward')]
    require(len({row['pid'] for row in phases})==1,'One actual profiled host PID required');pid=phases[0]['pid']
    require(len([r for r in phases if r['name']=='SFT/forward'])==len([r for r in phases if r['name']=='SFT/backward'])==6,
        'All6 original B1 forward/backward scopes required')
    ordered=sorted(modules,key=lambda row:(row['start'],row['id']));calls=companion['module_calls']
    require(len(ordered)==len(calls) and [r['name'] for r in ordered]==[r['label'] for r in calls],
        'Actual module scope entry order must exactly bind scalar registry')
    for row,call in zip(ordered,calls):row['module_call']=call
    indices={key:IntervalIndex(values) for key,values in [('module',modules),('custom',custom),('phase',phases)]}
    operators=[row for row in cpu if 'cpu_op' in row['cat'].split(',')];op_index=IntervalIndex(operators)
    by_ext=defaultdict(list);by_corr=defaultdict(list)
    for row in operators:
        if row['external'] is not None:by_ext[(row['pid'],row['external'])].append(row)
    for row in host:
        if row['correlation'] is not None:by_corr[row['correlation']].append(row)
    groups={};unknown=Counter();unknown_us=Counter();linked=[];copies=defaultdict(list);target_us=0.;strict_us=0.;temporal_us=0.
    def add(kind,key,operation,kernel):
        encoded=json.dumps([kind,*key],sort_keys=True);group=groups.setdefault(encoded,dict(scope_kind=kind,key=key,kernels=0,kernel_sum_us=0.,CPU_ids=set(),CPU_sum_us=0.,intervals=[],kernel_names=Counter()))
        group['kernels']+=1;group['kernel_sum_us']+=kernel['duration'];group['intervals'].append((kernel['start'],kernel['end']));group['kernel_names'][kernel['name']]+=1
        if operation['id'] not in group['CPU_ids']:group['CPU_ids'].add(operation['id']);group['CPU_sum_us']+=operation['duration']
    for kernel in gpu:
        if 'kernel' not in kernel['cat'].split(','):copies[kernel['cat']+'/'+kernel['name']].append(kernel);continue
        reason=None;operation=None;hosts=by_corr.get(kernel['correlation'],[]) if kernel['correlation'] is not None else []
        if kernel.get('device')!=0:reason='missing_or_other_visible_GPU_device'
        elif len(hosts)>1:reason='ambiguous_host_correlation'
        elif hosts:
            launch=hosts[0]
            if launch['pid']!=pid:reason='host_correlation_foreign_PID'
            else:
                candidates=by_ext.get((pid,launch['external']),[]) if launch['external'] is not None else []
                if len(candidates)>1:reason='ambiguous_host_External_ID'
                elif candidates:operation=candidates[0]
                else:operation,reason=nearest(op_index.containing(launch))
                if operation and not (operation['pid']==launch['pid'] and operation['thread']==launch['thread']
                    and operation['start']<=launch['start'] and operation['end']>=launch['end']):operation=None;reason='host_launch_not_contained_in_same_thread_CPU_operator'
        else:
            candidates=by_ext.get((pid,kernel['external']),[]) if kernel['external'] is not None else []
            if len(candidates)==1:operation=candidates[0]
            else:reason='missing_or_ambiguous_kernel_External_ID'
        if operation and kernel['external'] is not None:
            direct=by_ext.get((pid,kernel['external']),[])
            if len(direct)>1 or (len(direct)==1 and direct[0]['id']!=operation['id']):operation=None;reason='conflicting_or_ambiguous_host_kernel_External_ID'
        if operation is None:unknown[reason]+=1;unknown_us[reason]+=kernel['duration'];continue
        linked.append((kernel,operation));module,mstate=nearest(indices['module'].containing(operation));api,astate=nearest(indices['custom'].containing(operation))
        phase,pstate=nearest(indices['phase'].containing(operation));temporal,tstate=nearest(indices['phase'].containing(operation,False))
        strict_phase=phase['name'] if phase else 'unresolved_same_thread_phase'
        temporal_phase=temporal['name'] if temporal else 'unresolved_temporal_phase'
        width=labels[module['name']] if module else None
        if module:add('actual_MLP_same_PID_thread_containment',[width,strict_phase,temporal_phase],operation,kernel)
        if api:add('custom_API_same_PID_thread_containment',[api['name'],strict_phase,temporal_phase],operation,kernel)
        if operation['name'] in TARGETS:
            target_us+=kernel['duration'];strict_us+=kernel['duration'] if module or api else 0.
            temporal_us+=kernel['duration'] if temporal else 0.
            add('CPU_operator_exact_host_join',[operation['name'],width,api['name'] if api else None,strict_phase,temporal_phase,
                operation['input_shapes'],operation['input_types'],operation['input_strides']],operation,kernel)
    all_kernel=[row for row in gpu if 'kernel' in row['cat'].split(',')];unknown_total=math.fsum(unknown_us.values())
    resultgroups=[]
    for group in groups.values():
        group['CPU_operator_count']=len(group.pop('CPU_ids'));group['kernel_union_us']=intervals_union(group.pop('intervals'))
        group['kernel_names']=dict(group['kernel_names'].most_common(12));resultgroups.append(group)
    scope_calls=[]
    for row in modules+custom:
        phase,state=nearest(indices['phase'].containing(row));temporal,other=nearest(indices['phase'].containing(row,False))
        scope_calls.append(dict(scope=row['name'],width=labels.get(row['name']),pid=row['pid'],thread=row['thread'],CPU_inclusive_us=row['duration'],
            strict_same_thread_phase=phase['name'] if phase else None,alternative_same_PID_temporal_phase=temporal['name'] if temporal else None,
            temporal_join_is_causal_source_proof=False,module_call=row.get('module_call')))
    return dict(coverage=dict(threshold=.95,target_kernel_sum_us=target_us,unknown_kernel_sum_us=unknown_total,
        strict_same_thread_module_or_custom_API_kernel_sum_us=strict_us,
        strict_same_thread_scope_fraction=strict_us/(target_us+unknown_total) if target_us+unknown_total else 0.,
        strict_same_thread_scope95_gate_pass=target_us>0 and strict_us/(target_us+unknown_total)>=.95,
        alternative_temporal_phase_fraction=temporal_us/(target_us+unknown_total) if target_us+unknown_total else 0.,
        alternative_temporal_join_does_not_pass_strict_gate=True,earlier_FunctionEvent_typed_source95_gate='NOT_QUALIFIED_NO_FUNCTIONEVENT_OR_OPERATOR_SHAPE_CAPTURE'),
        groups=sorted(resultgroups,key=lambda item:item['kernel_sum_us'],reverse=True),scope_calls=scope_calls,
        unknown_kernel_join_reasons=dict(unknown),unknown_kernel_duration_us=dict(unknown_us),
        GPU=dict(kernel_events=len(all_kernel),raw_kernel_sum_us=math.fsum(row['duration'] for row in all_kernel),
            kernel_union_us=intervals_union([(row['start'],row['end']) for row in all_kernel]),host_joined_kernel_events=len(linked)),
        memory_copy_and_memset={name:dict(events=len(rows),sum_us=math.fsum(row['duration'] for row in rows),
            union_us=intervals_union([(row['start'],row['end']) for row in rows]),PCIe_wire_bytes_claim=False) for name,rows in copies.items()},
        raw_event_counts=dict(CPU=len(cpu),CUDA_host=len(host),GPU=len(gpu)),
        scope='Unique correlation/External-ID host joins bind CPU operators; same-PID/thread interval containment binds actual MLP/custom API scopes. Cross-thread outer SFT windows are explicit temporal alternatives only. Group kernel sums overlap and are not whole-step criticalpath time.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0,"payload_reads":0}');return
    began=time.monotonic();os.sched_setaffinity(0,{46,47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Local profile CPU110s')));signal.setitimer(signal.ITIMER_REAL,110)
    spec=read(args.plan);prepared=read(PREP)
    require(args.plan.resolve()==ADMITTED and set(spec)-set(prepared)=={'root_source_admission'}
        and spec['dispatch_admitted'] is True and spec['default_off'] is False,'Explicit exact CPU root admission required')
    for key,value in prepared.items():
        if key not in ('dispatch_admitted','default_off','source_sha256'):require(spec[key]==value,'Protected local reader prespec changed: '+key)
    require(all(spec['source_sha256'].get(name)==digest for name,digest in prepared['source_sha256'].items()),'Reader source closure omitted')
    for name,digest in spec['source_sha256'].items():require(sha(name)==digest,'Reader source changed: '+name)
    pin(spec['root_source_admission']);arms={}
    for arm in ('native','fused'):
        out,runtime,companion,labels,binding=admit(spec,arm)
        cpu,host,gpu=compact(trace_events(out/'rank0.trace.json'))
        analysis=analyze(cpu,host,gpu,companion,labels)
        rawcustom=Counter(row['name'].split('/')[-2]+'_'+row['name'].split('/')[-1] for row in cpu if row['name'].startswith('E2B/GELU/custom_'))
        require(dict(rawcustom)==runtime['custom_profile_calls'],'Raw custom scope count differs from actual scalar calls')
        analysis.update(binding=binding,trace_sha256=sha(out/'rank0.trace.json'),module_companion_sha256=sha(out/'rank0.source-attribution.json'),
            module_properties=runtime['module_properties'],custom_calls=runtime['custom_profile_calls'])
        arms[arm]=analysis;del cpu,host,gpu,companion,runtime
    result=dict(schema='e2b_local_GELU_model_SAC_profile_readout_v1',status='SOURCE_AND_RESOURCE_ADMITTED_DIAGNOSTIC_PROFILE_READOUT',
        created_utc=datetime.now(timezone.utc).isoformat(),arms=arms,
        numerical_admission_repeated=False,quality_admission=False,performance_qualified=False,automatic_promotion=False,
        fullsix_criticalpath_or_throughput_claim=False,DRAM_or_PCIe_bandwidth_claim=False,
        limits=['All6 original B1 examples on world1, no DDP or sixrank scheduling inference.',
            'Candidate-only custom record_function scopes add profiling overhead; no causal explanation of the earlier unprofiled3.43% regression from aggregate times alone.',
            'MLP-scoped aten::mul includes possible LoRA scaling; absent InputDims does not isolate the GELU product multiplication.',
            'Forward MLP scopes within a cross-thread SFT/backward window suggest checkpoint replay context, but temporal containment alone is not causal source proof.',
            'Operator shape/type/stride stay null when absent; module input metadata does not fill them. API and complete MLP scope costs are reported separately.'],
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_imports=0,GPU_calls=0))
    require(result['CPU_resources']['wall_seconds']<=110 and result['CPU_resources']['peak_RSS_bytes']<=2*2**30
        and not any(name in sys.modules for name in ('torch','numpy','vllm','transformers','triton')),'Strict bounded stdlib CPU resources failed')
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(dict(status=result['status'],CPU_resources=result['CPU_resources'])))


if __name__=='__main__':main()
