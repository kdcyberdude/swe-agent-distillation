"""Closed-only CPU reader for the bounded E2B functional-guard GRPO pilot."""
import argparse
from datetime import datetime,timezone
import hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OWNER='baseline32k-unsloth-E2B-GRPO32K-sharded-v10'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/OWNER
RESULT=ROOT/'benchmarks/results/training_perf'/OWNER/'reference.json'
OUT=HERE/'baseline32k-unsloth-E2B-parallel-readout-v10.json'
def read(path):
    with path.open('rb') as file:
        stat=os.fstat(file.fileno());raw=file.read(32*2**20+1)
    assert len(raw)<=32*2**20
    return json.loads(raw),dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),stat=[stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns])
def run():
    assert os.sched_getaffinity(0)=={44} and not OUT.exists()
    queue,qp=read(JOB/'receipt.json');parent,pp=read(JOB/'worker/controller.json');r,rp=read(RESULT)
    job,jp=read(JOB/'job.json');launch,lp=read(JOB/'launch.json');ap,ap_p=read(HERE/'baseline32k-unsloth-E2B-GRPO32K-sharded-admitted-v10.json')
    assert queue['label']==OWNER and queue['gpus']==[3,4]
    assert job['label']==OWNER and job['kind']=='diagnostic' and job['gpus']==[3,4] and job['timeout_seconds']==1000
    assert launch['job_sha256']==jp['sha256'] and launch['source_sha256']==job['source_sha256']
    assert launch['uuids']==ap['GPU_UUIDs'] and launch['boot_id']==ap['boot_id']
    assert parent['root_admission_sha256']==ap_p['sha256'] and parent['reference_receipt_sha256']==rp['sha256']
    assert parent['queue_ingress']['job_sha256']==jp['sha256'] and parent['queue_ingress']['actual_launch_pid']==launch['pid']
    assert parent['queue_ingress']['requested_lock_count']==3 and parent['queue_ingress']['all_requested_locks_held']
    assert launch['cores']==parent['actual_CPU_cores']
    assert r['schema']=='baseline32k_unsloth_E2B_GRPO32K_sharded_actual_v10' and r['closed'] is True
    assert job['source_sha256'][str(HERE/'baseline32k-unsloth-E2B-GRPO32K-sharded-admitted-v10.json')]==ap_p['sha256']
    matched_bytes=0
    for name,digest in job['source_sha256'].items():
        path=Path(name);assert path.suffix not in ('.pt','.safetensors','.so')
        raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==digest,name;matched_bytes+=len(raw)
    worker_path=HERE/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v10.py'
    prep,prep_pin=read(HERE/'baseline32k-unsloth-E2B-GRPO32K-sharded-PREP-v10.json')
    proof,proof_pin=read(HERE/'baseline32k-unsloth-E2B-GRPO32K-sharded-CPUproof-v10.json')
    assert hashlib.sha256(worker_path.read_bytes()).hexdigest()==prep['worker']['sha256']==proof['worker']['sha256']==job['source_sha256'][str(worker_path)]
    assert prep['CPU_source_proof']['sha256']==proof_pin['sha256'] and proof['passed'] and proof['key_absent_OP3_args_and_math_unchanged']
    assert job['source_sha256'][prep_pin['path']]==prep_pin['sha256'] and job['source_sha256'][proof_pin['path']]==proof_pin['sha256']
    basis=r.get('functional_observer_basis')
    if basis is not None:
        assert basis['candidate_worker_sha256']==proof['worker']['sha256'] and basis['unused_metadata_route_CPUproof_sha256']==proof_pin['sha256']
        assert basis['guard_AST_sha256']==proof['new_guard_AST_sha256'] and basis['actual_probe_guard_AST_sha256']==proof['old_probe_guard_AST_sha256']
        assert basis['reused_probe_requires_absent_removed_key'] and basis['compiled_opaque_kernel_internal_residency_qualified'] is False
    route_source=r.get('unused_functional_metadata_source');routes=r.get('unused_functional_metadata_routes',[])
    if route_source is not None:
        assert route_source==proof['native_loss_source_gate'] and route_source['removed_key']=='max_left_pad' and route_source['removed_key_unused_by_native_loss']
    for route in routes:
        assert route['removed_key']=='max_left_pad' and route['tensor_values_read'] is False
    profile=r.get('generation_profile');profile_binding=r.get('generation_profile_binding')
    trace=RESULT.parent/'generation-first-training.trace.json'
    trace_pin=None
    if trace.exists():
        before=trace.stat();digest=hashlib.sha256()
        with trace.open('rb') as file:
            for chunk in iter(lambda:file.read(1024*1024),b''):digest.update(chunk)
        after=trace.stat();assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
        trace_pin=dict(path=str(trace),bytes=after.st_size,sha256=digest.hexdigest(),post_export16MiB_limit_passed=after.st_size<=16*2**20)
    if profile is not None:
        assert profile['profiler_source_sha256']==prep['generation_profile']['actual_profiler_source_guard_sha256']
        assert all(profile[key] is False for key in ('record_shapes','profile_memory','with_stack','with_flops'))
        assert len(profile['calls'])<=32
    head=r.get('head_only_float_specialization');rejected=r.get('rejected_saved_tensor_metadata')
    functional=(queue['exit_code']==0 and parent['passed'] and r['passed'] and r.get('actual_global_step')==2 and r.get('verified_genuine_GRPO_updates',0)>=1)
    functional_boundaries=r.get('functional_boundary_guard',{});guard_scopes=r.get('computational_guard_scopes',{})
    labels=('forward_inputs','forward_outputs','saved_gradient','backward_inputs','backward_outputs')
    CUDA_boundary_witness=all(functional_boundaries.get('counts',{}).get(label,0)>0 for label in labels)
    functional_rejection=r.get('rejected_functional_boundary')
    occupancy=[item for call in r.get('sequence_occupancy',[]) for item in call.get('rows',[])]
    context=dict(configured_combined_cap=32768,actual_rows=len(occupancy),actual_max_combined_tokens=max((row['combined_tokens'] for row in occupancy),default=None),actual_mean_combined_tokens=(sum(row['combined_tokens'] for row in occupancy)/len(occupancy) if occupancy else None),full32768_occupancy_measured=any(row['combined_tokens']==32768 for row in occupancy) if occupancy else None,scope='Natural returned sequence lengths; configured cap does not establish32K occupancy or sustained32Kperformance.')
    positions=[dict(label=x['label'],passed=x.get('passed'),actual_parameter_cuda_indices=x.get('actual_parameter_cuda_indices'),embedding_device=x.get('embedding_device'),head_device=x.get('head_device'),tied_embedding_head=x.get('tied_embedding_head'),CPU_rotary_constants_metadata_not_activation_offload=x.get('CPU_rotary_constants_metadata_not_activation_offload'),scope=x.get('scope')) for x in r.get('placement_audits',[])]
    if functional:
        next_action='Root may prepare a bounded sustained600s baseline under the declared native math/context/quality cohort after resolving applicable fullpipeline numerical/quality requirements. Do not promote this diagnostic timing as a best or a hardware limit.'
    elif profile is not None and trace_pin is not None and not trace_pin['post_export16MiB_limit_passed']:
        next_action='Retain entire oversize failedcapture; bounded streaming CPUtrace analysis only. Keeppredeclared16MiB limit/failure, no retroactivepromotion/truncation or blindGPUretry.'
    elif profile is not None and trace_pin is None:
        next_action='Diagnose actual profiler restoration failure against temporary native generation-wrapper ownership; retain32call CPUmetadata and all failures. No CUDAtrace attribution or numerical/training failure inference. Prepare smallest source-backed observer correction, never alter native math or blindrerun.'
    elif functional_rejection:
        next_action='Use the first native functional rejected-boundary metadata to locate the actualCPU computational tensor source. Keep strict rejection and original math; smallest source/operation-level diagnosis before a new model pilot.'
    elif rejected:
        next_action='Use the retained first rejected saved-tensor metadata/caller stack to identify the next local source primitive or guard mismatch. Keep strict rejection; no CPUfloat whitelist and no blind GPU rerun. Numerical/reference operation screen precedes any new arithmetic or compile change.'
    else:
        next_action='Root diagnoses the first retained local exception/stack or timeout scope before preparing the next bounded hypothesis. Missing helper or learner evidence remains unknown.'
    result=dict(schema='baseline32k_unsloth_E2B_parallel_readout_v10',created_UTC=datetime.now(timezone.utc).isoformat(),status='PASS_FUNCTIONAL_PILOT_ONLY' if functional else 'CLOSED_FUNCTIONAL_PILOT_FAILURE',evidence=dict(queue=qp,parent=pp,reference=rp,job=jp,launch=lp,admission=ap_p),closed_source_join=dict(all_matches=True,source_count=len(job['source_sha256']),bytes=matched_bytes),allocation=dict(physical_GPUs=[3,4],UUIDs=launch['uuids'],CPU_ids=launch['cores'],boot_id=launch['boot_id'],queue_kind=job['kind'],ownership_scope='Recorded admitted leases/UUIDs/cleanup only; no fresh GPU availability measurement'),durable_storage=parent.get('durable_storage'),cleanup=dict(owned_consumer_removed=parent.get('owned_consumer_removed'),container_state=parent.get('container_state'),cleanup_error=parent.get('cleanup_error')),actual_outcome=dict(worker_passed=r['passed'],parent_passed=parent['passed'],queue_exit_code=queue['exit_code'],worker_error=r.get('error'),parent_error=parent.get('error'),stage=r['stage'],actual_global_step=r.get('actual_global_step'),verified_genuine_GRPO_updates=r.get('verified_genuine_GRPO_updates'),steps=r.get('steps',[])),unused_metadata_routing=dict(source_gate=route_source,actual_routes=routes,CPU_proof=proof_pin,PREP=prep_pin,old_GPU_helper_AST=proof['old_probe_guard_AST_sha256'],new_helper_AST=proof['new_guard_AST_sha256'],scope='Only source-unused metadata dropped; oldGPUprobe math evidence and newCPUroute evidence remain separate.'),generation_profile_capture=dict(metadata=profile,binding=profile_binding,trace=trace_pin,scope='Diagnostic only; no trace means CPUmodelcallmetadata only and CUDAkernels/transfers/compile attribution unknown.'),head_specialization=head,computational_guard_scopes=guard_scopes,native_functional_boundary_guard=functional_boundaries,required_functional_CUDA_boundaries_witnessed=CUDA_boundary_witness,first_rejected_functional_boundary=functional_rejection,functional_observer_basis=r.get('functional_observer_basis'),strict_activation_guard=dict(saved_tensor_devices=r.get('saved_tensor_devices'),first_rejected_metadata=rejected,CPU_float_exception_admitted=False),hardware=r.get('hardware'),placement=positions,shared_KV_metadata=r.get('shared_kv_devices'),actual_sequence_occupancy=r.get('sequence_occupancy'),context_occupancy_summary=context,single_turn_calls=r.get('single_turn_calls'),generation=r.get('generation'),loss_inputs=r.get('loss_inputs'),reward_groups=r.get('reward_groups'),OP2_basis=r.get('head_operation_basis'),checkpoints=r.get('checkpoints'),partial_checkpoint_error=r.get('partial_checkpoint_error'),fixed_heldout_probes=r.get('heldout'),failure_traceback=r.get('traceback'),actual_first_divergence='First native functional CPUboundary metadata' if functional_rejection else ('First strict savedCPUfloat metadata/stack' if rejected else ('Retained worker exception/stack' if not functional else None)),bounded_timing=dict(queue_wall_seconds=queue.get('wall_seconds'),worker_wall_seconds=r.get('seconds'),training_wall_seconds=r.get('training_wall_seconds'),scope='Concurrent diagnostic host walls include observers/setup and nested phases. No throughput/MFU/energy/speedup or equivalent-quality comparison.'),qualification=dict(functional_completecycle=functional,numerical_wholepipeline=None,pilot_training_quality=None,broader_quality=None,best_configuration_promotion=False,sustained600s32K_MFU=None,HBM_bandwidth=None,qualified_PCIe_wire_bandwidth=None,board_energy=None,comparable_speedup=None,OP2_overall_passed=False),next_precise_action=next_action,resources=dict(CPU=44,RAM_limit_MiB=2048,framework_imports=0,GPU_Docker_AP_queue_Git_actions=0,model_tensor_payload_reads=0))
    OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(status=result['status'],path=str(OUT),sha256=hashlib.sha256(OUT.read_bytes()).hexdigest())))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--read',action='store_true')
    if parser.parse_args().read:run()
    else:print('{"default_off":true,"frameworks_GPU_Docker_calls":0,"model_payload_reads":0}')
