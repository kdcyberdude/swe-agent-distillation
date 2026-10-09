"""Tiny synthetic host/scope joins and actual-contract-shaped archive proof."""
import copy
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import FunctionType

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    began=time.monotonic();os.sched_setaffinity(0,{46,47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    import e2b_gelu_product_local_profile_readout_resume_20261008 as reader
    checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(dict(name=name,passed=True))
    def rejects(name,fn):
        try:fn()
        except ValueError:check(name,True)
        else:raise AssertionError(name)
    counter=[0]
    def event(name,start,end,thread=1,external=None,correlation=None,cat='cpu_op',pid=10,**extra):
        counter[0]+=1
        return dict(id=counter[0],name=name,start=start,end=end,duration=end-start,thread=thread,pid=pid,cat=cat,
            external=external,correlation=correlation,input_shapes=None,input_types=None,input_strides=None,**extra)
    label='E2B/module/model.layers.0.mlp/Gemma4TextMLP'
    phases=[]
    for index in range(6):
        offset=index*200;phases.extend([event('SFT/forward',offset,offset+50,cat='user_annotation'),event('SFT/backward',offset+60,offset+120,cat='user_annotation')])
    module=event(label,10,40,cat='user_annotation');op=event('aten::gelu',20,24,external=7)
    api=event('E2B/GELU/custom_backward/12288',65,90,thread=2,cat='user_annotation');bw=event('aten::gelu_backward',70,75,thread=2,external=8)
    host=[event('cudaLaunchKernel',21,22,external=7,correlation=9,cat='cuda_runtime'),event('cudaLaunchKernel',71,72,thread=2,external=8,correlation=10,cat='cuda_runtime')]
    gpu=[event('native-gelu-kernel',25,28,external=7,correlation=9,cat='kernel',pid=0,device=0),
        event('native-bw-kernel',76,78,external=8,correlation=10,cat='kernel',pid=0,device=0)]
    call=dict(ordinal=0,label=label,input_metadata=[dict(shape=[1,10,1536],stride=[15360,1536,1],dtype='torch.bfloat16',device='cuda:0')],grad_enabled=True)
    companion=dict(module_calls=[call]);cpu=phases+[module,op,api,bw];labels={label:6144}
    result=reader.analyze(copy.deepcopy(cpu),copy.deepcopy(host),copy.deepcopy(gpu),companion,labels)
    check('unique_same_PID_runtime_External_kernel_joins',result['GPU']['host_joined_kernel_events']==2)
    check('async_kernel_after_CPU_return_still_causal_host_launch',result['GPU']['kernel_events']==2)
    check('same_thread_actual_module_and_custom_API_scope',result['coverage']['strict_same_thread_scope_fraction']==1)
    backward=next(row for row in result['scope_calls'] if row['scope']==api['name'])
    check('cross_thread_backward_is_temporal_alternative_only',backward['strict_same_thread_phase'] is None
        and backward['alternative_same_PID_temporal_phase']=='SFT/backward' and backward['temporal_join_is_causal_source_proof'] is False)
    check('old_typed95_gate_not_relabelled',result['coverage']['earlier_FunctionEvent_typed_source95_gate'].startswith('NOT_QUALIFIED'))
    check('operator_missing_shapes_remain_missing',all(group['key'][-3:]==[None,None,None] for group in result['groups'] if group['scope_kind']=='CPU_operator_exact_host_join'))
    result=reader.analyze(copy.deepcopy(cpu),host+[dict(host[0],id=999)],gpu,companion,labels)
    check('ambiguous_correlation_rejects_and_enters95_denominator',result['unknown_kernel_join_reasons'].get('ambiguous_host_correlation')==1
        and result['coverage']['strict_same_thread_scope95_gate_pass'] is False)
    result=reader.analyze(copy.deepcopy(cpu)+[dict(op,id=998)],host,gpu,companion,labels)
    check('ambiguous_External_ID_rejects',result['unknown_kernel_join_reasons'].get('ambiguous_host_External_ID')==1)
    result=reader.analyze(copy.deepcopy(cpu),[dict(host[0],pid=20),host[1]],gpu,companion,labels)
    check('foreign_host_PID_rejects',result['unknown_kernel_join_reasons'].get('host_correlation_foreign_PID')==1)
    result=reader.analyze(copy.deepcopy(cpu),host,[dict(gpu[0],external=8),gpu[1]],companion,labels)
    check('host_kernel_External_ID_conflict_rejects',result['unknown_kernel_join_reasons'].get('conflicting_or_ambiguous_host_kernel_External_ID')==1)
    result=reader.analyze(copy.deepcopy(cpu),host,[dict(gpu[0],device=1),gpu[1]],companion,labels)
    check('wrong_visible_GPU_rejects',result['unknown_kernel_join_reasons'].get('missing_or_other_visible_GPU_device')==1)
    unrelated=[dict(module,start=40,end=50,duration=10),*phases,op,api,bw]
    result=reader.analyze(unrelated,host,gpu,companion,labels)
    check('disjoint_module_not_assigned',not any(group['scope_kind']=='actual_MLP_same_PID_thread_containment' for group in result['groups']))
    ambiguous=copy.deepcopy(cpu)
    other=next(row for row in ambiguous if row['id']==phases[3]['id'])
    other.update(start=phases[1]['start'],end=phases[1]['end'],duration=phases[1]['duration'],thread=3)
    result=reader.analyze(ambiguous,host,gpu,companion,labels)
    check('ambiguous_cross_thread_outer_phase_unresolved',next(row for row in result['scope_calls'] if row['scope']==api['name'])['alternative_same_PID_temporal_phase'] is None)
    # Actual metadata contracts only; synthetic runtime/result/trace output below.
    arm='native';stem='e2b-gelu-product-local-profile-resume-20261008-native-'
    preparation=json.loads((HERE/(stem+'preparation-v1.json')).read_text())
    plan=json.loads((HERE/(stem+'admitted-plan-v2.json')).read_text());manifest=json.loads((HERE/(stem+'manifest-v2.json')).read_text())
    contract=dict(preparation=dict(path=str(HERE/(stem+'preparation-v1.json')),sha256=sha(HERE/(stem+'preparation-v1.json'))),
        admitted_plan=dict(path=str(HERE/(stem+'admitted-plan-v2.json')),sha256=sha(HERE/(stem+'admitted-plan-v2.json'))),
        manifest=dict(path=str(HERE/(stem+'manifest-v2.json')),sha256=sha(HERE/(stem+'manifest-v2.json'))),
        job=str(reader.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_gelu_product_local_profile_resume_20261008_native_gpu1_v2'))
    jobpath=Path(contract['job']);out=jobpath/'worker';actual=[s.replace('{output}',str(out)) for s in manifest['command']]
    runtime=dict(schema='e2b_gelu_product_local_model_profile_runtime_v1',completed=True,error=None,arm='native',rank=0,world_size=1,
        physical_GPU=1,UUID=reader.UUID,capability=[12,0],plan_sha256=contract['admitted_plan']['sha256'],entry_sha256=plan['entry']['sha256'],
        original_SFT_delegations=1,profile_repetition=1,warmup_repetition=0,original_examples_per_update=6,actual_microbatch_size=1,
        original_loss_weight='world1/global_target_tokens; six original B1 examples sequentially per update',distributed_initialized=False,
        original_SAC_policy_unchanged=True,observer_tensor_clones=0,observer_retained_tensor_references=0,FunctionEvent_decoding=False,
        key_averages_table=False,with_stack=False,record_shapes=False,original_methods_restored=True,CPU_affinity=[0],torch_threads=1,
        torch_interop_threads=1,wall_seconds=20.,peak_RSS_bytes=2**30,peak_allocator_reserved_bytes=20*2**30,
        source_main_forks={path:dict(kind=kind,original_source_sha256=plan['source_sha256'][path],executed_main_AST_sha256=plan['executed_main_AST_sha256'][kind])
            for path,kind in [(plan['compact_wrapper'],'compact'),(plan['pointer_wrapper'],'pointer'),(plan['sft_worker'],'sft')]},
        module_properties=[dict(label='module'+str(i),hidden_size=1536,intermediate_size=6144 if i<34 else 12288) for i in range(35)],
        fullsix_gradient_equivalence_claim=False,quality_admission=False,performance_qualified=False,automatic_promotion=False)
    raw=dict(schema='e2b_pointer_raw_source_attribution_v2',raw_chrome_trace='rank0.trace.json',tensor_values_captured=0,tensor_references_retained_by_observer=0,
        FunctionEvent_decoding=False,key_averages_table=False,export_stacks=False,module_calls=[dict(call,label='module0')])
    result=dict(workload='SFT',world_size=1,uuids=[reader.UUID],model='e2b',profiled_repetition=1,diagnostic_timing=True,trajectory=True,
        assignment='original',checkpoint_cache='mlp_window_capacity',softmax='window_pointer_av_4090',
        inputs_sha256=plan['source_sha256'][str(reader.ROOT/'benchmarks/results/training_perf/inputs/sft_e2b_8k_varying_v1.json')],
        per_rank=[dict(rows=[dict(repetition=i,gradient_sha256='0'*64) for i in (0,1)])])
    launch=dict(job_sha256='job-hash',source_sha256=manifest['source_sha256'],command=actual,gpus=[1],uuids=[reader.UUID])
    receipt=dict(command=actual,gpus=[1],exit_code=0,reason='completed',timed_out=False,wall_seconds=25.)
    values={str(jobpath/'job.json'):manifest,str(jobpath/'launch.json'):launch,str(jobpath/'receipt.json'):receipt,
        str(out/'gelu-product-local-profile-runtime.json'):runtime,str(out/'result.json'):result,str(out/'rank0.source-attribution.json'):raw}
    metadata={contract['preparation']['path']:preparation,contract['admitted_plan']['path']:plan,contract['manifest']['path']:manifest,
        plan['root_source_admission']['path']:dict(source_review='synthetic')}
    def fake_sha(path):
        path=str(path)
        if path==str(jobpath/'job.json'):return 'job-hash'
        if '/sources/' in path:return Path(path).name
        return manifest['source_sha256'].get(path,'synthetic')
    namespace=dict(reader.__dict__,read=lambda path:copy.deepcopy(values[str(path)]),pin=lambda spec:copy.deepcopy(metadata[spec['path']]),sha=fake_sha)
    admit=FunctionType(reader.admit.__code__,namespace)
    admitted=admit(dict(arms={'native':contract}),'native');check('full_synthetic_actual_contract_shaped_admission',admitted[0]==out)
    for key,value in [('world_size',6),('record_shapes',True),('original_SFT_delegations',2),('observer_tensor_clones',1),('quality_admission',True),('completed',False)]:
        saved=runtime[key];runtime[key]=value;rejects('runtime_bad_'+key,lambda:admit(dict(arms={'native':contract}),'native'));runtime[key]=saved
    receipt['wall_seconds']=241.;rejects('strict_queue_overrun_rejects',lambda:admit(dict(arms={'native':contract}),'native'));receipt['wall_seconds']=25.
    check('no_actual_outputs_or_frameworks_loaded',not any(n in sys.modules for n in ('torch','numpy','vllm','transformers','triton')))
    report=dict(schema='e2b_local_GELU_profile_readout_CPU_proof_v1',status='PASS',created_utc=datetime.now(timezone.utc).isoformat(),
        check_count=len(checks),checks=checks,reader=dict(path=str(Path(reader.__file__)),sha256=sha(reader.__file__)),
        proof_source=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)),wall_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CPU_affinity=sorted(os.sched_getaffinity(0)),
        actual_framework_imports=0,GPU_calls=0,actual_profile_trace_or_runtime_reads=0,
        scope='Synthetic joins/archive use actual frozen plan/manifest metadata only. Timing/error/output payloads remain unread before prospective freeze. Strict same-thread and oldtyped95 gates are never promoted by cross-thread temporal coverage.')
    with (HERE/'e2b-gelu-product-local-profile-readout-resume-20261008-cpu-proof-v1.json').open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),wall_seconds=report['wall_seconds'],peak_RSS_bytes=report['peak_RSS_bytes'])))


if __name__=='__main__':main()
