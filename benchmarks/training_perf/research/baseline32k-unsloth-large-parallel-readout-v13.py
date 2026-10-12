"""Closed-only original large profile worker10 functional/guard/checkpoint metadata; no tensor reads."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import resource
import time

H=Path(__file__).resolve().parent;ROOT=H.parents[2];B=ROOT/'benchmarks/results/training_perf'
LABEL='baseline32k-unsloth-large-GRPO32K-sharded-v13';JOB=B/'gpu_queue/jobs'/LABEL;DURABLE=B/LABEL
OUT=H/'baseline32k-unsloth-large-parallel-readout-v13.json'


def read(path,cap=2**20):
    before=path.stat();assert before.st_size<=cap
    raw=path.read_bytes();after=path.stat()
    assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
    return raw,dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def select(row,keys):return {key:row.get(key) for key in keys}


def profile_summary(worker):
    profile=worker.get('generation_profile',{});snapshots={}
    for phase,value in profile.get('quant_state_snapshots',{}).items():
        groups={}
        for row in value['modules']:
            key=json.dumps([row.get(k) for k in ('module_training','quant_state_present','quant_state_training','layout','bits','dtype','fast_cache_is_None')])
            groups[key]=groups.get(key,0)+1
        snapshots[phase]=dict(module_count=value['module_count'],grad_enabled=value['grad_enabled'],state_histogram=[dict(state=json.loads(key),count=count) for key,count in groups.items()],columns=['module_training','quant_state_present','quant_state_training','layout','bits','dtype','fast_cache_is_None'],scope=value['scope'])
    trace=DURABLE/'generation-first-training.trace.json';trace_ref=None
    if trace.exists():
        before=trace.stat();digest=hashlib.sha256()
        with trace.open('rb') as stream:
            for chunk in iter(lambda:stream.read(2**20),b''):digest.update(chunk)
        after=trace.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
        trace_ref=dict(path=str(trace),bytes=after.st_size,sha256=digest.hexdigest(),declared_16MiB_acceptance_passed=after.st_size<=16*2**20,
            oversize_retained=True,payload_parsed_by_closedreader=False)
    if trace_ref is not None:assert trace_ref['bytes']==profile['trace_bytes']
    return dict(binding=worker.get('generation_profile_binding'),state=select(profile,('attempted','active','restored','inner_forward_restored','soft_stop_seconds','maximum_calls','trace_bytes','profiler_source_sha256','record_shapes','profile_memory','with_stack','with_flops')),
        completed_call_count=len(profile.get('calls',[])),calls=[select(row,('start_ns','end_ns','input_shapes','cache_class','offloading')) for row in profile.get('calls',[])],
        actual_cache_layer_classes=profile.get('calls',[{}])[0].get('cache_layer_classes') if profile.get('calls') else None,
        cached_INT4_state=snapshots,trace=trace_ref,scope='First traininggeneration diagnostic includingprefill/compile/decoder; profilerhasoverhead andintrinsicstop synchronization. Slotmetadata is not actualfusedkernel proof; trace causalanalysis separate. No MFU/whole600/performance qualification.')


def main():
    began=time.monotonic();assert not OUT.exists()
    raw,qr=read(JOB/'receipt.json');queue=json.loads(raw)
    raw,pr=read(JOB/'worker/controller.json');parent=json.loads(raw)
    raw,wr=read(DURABLE/'reference.json',32*2**20);worker=json.loads(raw)
    raw,jr=read(JOB/'job.json');job=json.loads(raw)
    raw,lr=read(JOB/'launch.json');launch=json.loads(raw)
    assert queue['reason']=='completed' and isinstance(queue['exit_code'],int)
    assert worker['closed'] is True and parent['reference_receipt_sha256']==wr['sha256']
    assert launch['job_sha256']==parent['queue_ingress']['job_sha256']==jr['sha256']
    assert launch['pid']==parent['queue_ingress']['actual_launch_pid'] and launch['source_sha256']==job['source_sha256']
    wp=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v10.py';source=read(wp)[1]
    assert source['sha256']=='b05d8f4a1a73a451c19dfa308ee04783a5667ccc08ecf5b30a139897fc3b3667'
    assert job['source_sha256'][str(wp)]==source['sha256']
    proof_path=H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v10.json'
    proof_raw,proof_ref=read(proof_path);proof=json.loads(proof_raw)
    assert proof_ref['sha256']=='28220751905623a97995a86097068d8e5c0d304c647c41f21a7bef3da371a309'
    assert job['source_sha256'][str(proof_path)]==proof_ref['sha256']
    assert proof['passed'] and proof['worker']['sha256']==source['sha256'] and proof['key_absent_OP3_args_and_math_unchanged']
    assert proof['new_guard_AST_sha256']=='cbedee1910dc0ae9208918989c50540ca8df8fe0f49037602d59df9167a24f44'
    assert proof['old_probe_guard_AST_sha256']=='95d784d4dc06c60fc18fc8e1b1374662cfe51b1c47f807c2d2e356709e35e134'
    review_ref=read(H/'baseline32k-unsloth-largeprofile-independent-review-v1.json')[1]
    assert review_ref['sha256']=='f1dbf36cdffb297ce64436b487b77ac9c9a59a42db91a063984095aba29016af'
    routing_source=worker.get('unused_functional_metadata_source');routes=worker.get('unused_functional_metadata_routes',[])
    assert isinstance(routes,list) and len(routes)<=16384
    for row in routes:
        assert row['removed_key']=='max_left_pad' and row['tensor_values_read'] is False
        assert row['keypath'] in ('args[11].max_left_pad','kwargs.extra_kwargs.max_left_pad')
    phases={name:[select(row,('status','started_UTC','closed_UTC','host_call_seconds','wall_seconds','error','batch_rows','prompt_slots','output_token_slots',
        'requested_EOS','requested_PAD_config','requested_PAD_kwarg','slots_not_EOS_filtered')) for row in worker.get(name,[])]
        for name in ('generation','single_turn_calls','rollouts','training_calls')}
    scopes=worker.get('computational_guard_scopes',{});boundaries=worker.get('functional_boundary_guard',{});roles=('forward_inputs','forward_outputs','saved_gradient','backward_inputs','backward_outputs')
    counts={name:boundaries.get('counts',{}).get(name,0) for name in roles}
    functional=bool(queue['exit_code']==0 and parent['passed'] and worker['passed'] and worker.get('actual_global_step')==2
        and worker['verified_genuine_GRPO_updates']>=1 and parent.get('owned_consumer_removed')
        and scopes.get('model_forward_calls',0)>0 and all(counts.values()) and scopes.get('restored') is True)
    head=worker.get('head_only_float_specialization',{});stops=worker.get('native_stop_contract',{});preflight=worker.get('native_stop_binding_preflight',[])
    if functional:
        assert head['configuration_restored'] and head['original_helper_restored'] and head['exception_calls']==0
        assert len(preflight)==3 and all(row['all_equal'] for row in preflight)
        assert stops['native_stop_ids']==[1,106,50] and stops['native_PAD']==0
        assert routing_source['loss_AST_sha256']=='9fbc414ca596a63bd9b491ec041c91e8112a5243c1ebab94388ab5be8bcea12b'
        assert routing_source['removed_key_unused_by_native_loss'] and routing_source['all_kwargs_uses_literal_get']
        assert not routing_source['wholesale_kwargs_forward_or_return']
        basis=worker['functional_observer_basis']
        assert basis['guard_AST_sha256']==proof['new_guard_AST_sha256'] and basis['actual_probe_guard_AST_sha256']==proof['old_probe_guard_AST_sha256']
        assert basis['unused_metadata_route_CPUproof_sha256']==proof_ref['sha256'] and basis['reused_probe_requires_absent_removed_key'] is True
        assert basis['candidate_worker_sha256']==source['sha256'] and basis['compiled_opaque_kernel_internal_residency_qualified'] is False
    checkpoints=[]
    for row in worker['checkpoints']:
        files=[]
        for item in row['files']:
            rel=Path(item['path']);assert not rel.is_absolute() and '..' not in rel.parts
            path=DURABLE/rel;size=path.stat().st_size;assert size==item['bytes']
            files.append(dict(path=str(path),bytes=size,worker_recorded_sha256=item['sha256'],stat_matches_record=True,payload_hash_rechecked=False))
        checkpoints.append(dict(**select(row,('label','global_step','adapter_tensor_bytes','optimizer_rng_tensor_bytes','initial_full_adapter_present','seconds')),files=files))
    placements=[]
    for row in worker['placement_audits']:
        devices=sorted({item['device'] for item in row['parameters']})
        states=row.get('optimizer_tensors',[])
        placements.append(dict(**select(row,('label','actual_parameter_CUDA_indices','actual_hf_device_map_present','tied_embedding_head')),
            parameter_device_bytes={d:sum(item['bytes'] for item in row['parameters'] if item['device']==d) for d in devices},
            optimizer_state_count=len(states),optimizer_state_devices=sorted({item['device'] for item in states}),
            permitted_CPU_step_scalar_count=sum(item.get('CPU_step_scalar') is True for item in states)))
    gradient_audit=worker.get('gradient_audit',{})
    shape_rows=gradient_audit.get('decoder_input_gradients',[])
    loss=worker['loss_inputs'];active=sum(row['active_completion_tokens'] for row in loss) if loss and all(row.get('coverage_known') for row in loss) else None
    prompts=sum(row['prompt_tokens'] for row in loss) if loss and all(row.get('coverage_known') for row in loss) else None
    error=worker.get('error');rejected=worker.get('rejected_saved_tensor_metadata') or worker.get('rejected_functional_boundary')
    next_decision=('Functional2 passed. Prepare actual600s+tenminute-window metadata/counter readiness, then a short source-pinned profile of generation, packeddecode, model/head/functionalVJP andcheckpoint overhead. Qualifying comparison must reserveall0–5 andjoin actualusefulwork, fullhardware/active denominators andeachGPU DRAM/PCIe/energy; nooptimizations fromconcurrent wall alone.' if functional else
        'Select nextbounded repair onlyfrom actualterminalstage/error/firstrejection andpreserve allpaidgeneration/reward/mask/state evidence. No blindsame retry, CPU exemption, numericalpolicy change or600s performance promotion.')
    record=dict(schema='baseline32k_unsloth_large_parallel_closed_readout_v13',created_UTC=datetime.now(timezone.utc).isoformat(),passed_readout=True,
        evidence=[qr,pr,wr,jr,lr,source,read(H/'baseline32k-unsloth-large-GRPO32K-sharded-controller-v13.py')[1],
            read(H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v10.json')[1],proof_ref,review_ref,read(Path(__file__).resolve())[1]],
        outcome=dict(label=LABEL,queue_exit_code=queue['exit_code'],consumer_exit_code=parent.get('exit_code'),worker_passed=worker['passed'],worker_closed=True,
            stage=worker['stage'],error=error,parent_error=parent.get('error'),worker_seconds=worker['seconds'],parent_seconds=parent['seconds'],queue_seconds=queue.get('wall_seconds'),
            actual_global_step=worker.get('actual_global_step'),optimizer_callback_count=len(worker['steps']),verified_genuine_GRPO_updates=worker['verified_genuine_GRPO_updates'],
            actual_CPU_ids=parent.get('actual_CPU_cores'),owned_consumer_removed=parent.get('owned_consumer_removed'),cleanup_error=parent.get('cleanup_error'),OOMKilled=parent.get('container_state',{}).get('OOMKilled')),
        actual_functional_complete=functional,
        scoped_model_guard=scopes,actual_functional_CUDA_role_counts=counts,last_functional_tensor_metadata=boundaries.get('last'),
        saved_tensor_device_counts=worker.get('saved_tensor_devices'),first_rejected_tensor_metadata=rejected,
        unused_functional_metadata_source=routing_source,unused_functional_metadata_routes=routes,
        metadata_route_evidence=dict(current_CPUproof=proof_ref,actual_old_GPUprobe_helper_AST_sha256=proof['old_probe_guard_AST_sha256'],
            current_helper_AST_sha256=proof['new_guard_AST_sha256'],key_absent_probe_math_unchanged=True,
            present_key_source_proved_unused_after_alignment=True,new_helper_GPUprobe_repeated=False,
            scope='The retained actual OP3 used old95. Newcbed routing has separate source/CPU evidence; this job alone establishes its actual full-model outcomes. No whole-pipeline residency or numerical quality promotion.'),
        generation_profile=profile_summary(worker),
        head_specialization=head,native_STOP_contract=select(stops,('native_stop_ids','native_PAD','original_scalar_trainer_EOS','original_tokenizer_EOS','calls')),
        native_STOP_fullmodule_preflight=preflight,normalized_operation_basis=worker.get('functional_observer_basis'),
        actual_runtime_placement=placements,actual_packed_audits=[select(row,('label','packed_module_count')) for row in worker.get('packed_audits',[])],
        gradient_flow_audit=gradient_audit,genuine_update_callbacks=worker['steps'],
        rewards=[select(row,('components','total_rewards','population_std','coverage_known')) for row in worker['reward_groups']],
        learner_loss_inputs=[select(row,('active_completion_tokens','prompt_tokens','completion_slots','coverage_known','nonzero_advantages','finite_advantages','advantage_values','host_call_seconds')) for row in loss],
        occupancy=dict(configured_cap=32768,active_learner_completion_mask_tokens=active,learner_prompt_mask_tokens=prompts,
            actual_decoder_input_gradient_shapes=shape_rows,returned_generation_rows=[call.get('rows') for call in stops.get('calls',[]) if call.get('status')=='returned'],
            generated_output_slots=sum(row['output_token_slots'] for row in worker['generation'] if row.get('status')=='returned'),
            scope='Actual retained sparsegradient/contextshapes andpostcrop EOS-inclusive rows only. Generation slots includepadding. Short occupancydoesnot prove32Kcapacity orusefulFLOPs.'),
        checkpoint_metadata=checkpoints,checkpoint_budget_scope='Initialcheckpoint recordsadapterhashes/RNG, with nofullinitial adapterpayload. Countactualserialized files only; final/partialadapter+optimizer statewithinexisting2GiBoutput and1126MiBperfile limits. Readerdoesnot opentensorpayloads.',
        phase_host_intervals=phases,heldout=[dict(**select(row,('label','passed','output_tokens','seconds','RNG_restored','actual_rng_equal')),
            matrices=[select(item,('seed','n','amax','mse','tolerance','passed')) for item in row.get('matrices',[])]) for row in worker.get('heldout',[])],
        next_causal_decision=next_decision,
        qualification=dict(functional_two_callbacks_with_actual_genuine_update=functional,full_pipeline_residency=False,numerical_pipeline=False,
            quality=False,convergence=False,full_context_32K_fit=False,sustained600s=False,concurrent_comparable_speed=False,MFU=None,DRAM_bandwidth=None,PCIe_bandwidth=None,board_energy=None),
        independent_execution=dict(CPU=43,max_RAM_GiB=2,framework_GPU_Docker_AP_queue_Git_network_tensor_model_DSO_calls=0,metadata_only=True,
            seconds=time.monotonic()-began,maximum_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    raw=json.dumps(record,indent=2,allow_nan=False)+'\n';assert len(raw.encode())<=256*2**10
    with OUT.open('x') as stream:stream.write(raw)
    print(json.dumps(dict(path=str(OUT),bytes=len(raw.encode()),sha256=hashlib.sha256(raw.encode()).hexdigest(),functional=functional)))


if __name__=='__main__':main()
