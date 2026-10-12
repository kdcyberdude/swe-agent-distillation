"""Closed-only CPU joins: native functional result and failed diagnostic trace separate."""
import argparse, hashlib, json, os, resource
from datetime import datetime, timezone
from pathlib import Path
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
B=ROOT/'benchmarks/results/training_perf'
LABEL='baseline32k-unsloth-E2B-copy-profile-v12'
JOB=B/'gpu_queue/jobs'/LABEL
RESULT=B/LABEL/'reference.json'
OUT=H/'baseline32k-unsloth-E2B-copy-profile-closed-readout-v12.json'


def read(path):
    raw,pin=file_pin(path,read_bytes=True)
    assert pin['bytes']<=32*2**20
    return json.loads(raw),pin


def file_pin(path,read_bytes=False):
    path=Path(path);before=path.stat();digest=hashlib.sha256();parts=[]
    assert before.st_size<=384*2**20
    with path.open('rb') as file:
        for part in iter(lambda:file.read(1024*1024),b''):
            digest.update(part)
            if read_bytes:parts.append(part)
    after=path.stat();signature=lambda s:[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
    assert signature(before)==signature(after),'Retained input changed'
    pin=dict(path=str(path),bytes=after.st_size,sha256=digest.hexdigest(),stat=signature(after))
    return b''.join(parts) if read_bytes else None,pin


def run():
    assert os.sched_getaffinity(0)=={43} and not OUT.exists()
    resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,1536*2**20))
    q,qp=read(JOB/'receipt.json');c,cp=read(JOB/'worker/controller.json');r,rp=read(RESULT)
    job,jp=read(JOB/'job.json');launch,lp=read(JOB/'launch.json')
    ap_path=H/'baseline32k-unsloth-E2B-copy-profile-admitted-v12.json';ap,app=read(ap_path)
    assert q['label']==job['label']==LABEL and job['kind']=='diagnostic' and job['gpus']==q['gpus']==[3,4]
    assert q['reason']=='completed' and not q['timed_out'] and r['closed']
    assert launch['job_sha256']==jp['sha256'] and launch['source_sha256']==job['source_sha256']
    assert launch['boot_id']==ap['boot_id'] and launch['uuids']==ap['GPU_UUIDs']
    assert c['root_admission_sha256']==app['sha256'] and c['reference_receipt_sha256']==rp['sha256']
    assert c['queue_ingress']['job_sha256']==jp['sha256'] and c['queue_ingress']['actual_launch_pid']==launch['pid']
    assert c['queue_ingress']['all_requested_locks_held'] and c['queue_ingress']['requested_lock_count']==3
    assert launch['cores']==c['actual_CPU_cores'] and c['durable_output']==str(RESULT.parent.resolve())
    source_bytes=0
    for name,digest in job['source_sha256'].items():
        path=Path(name);assert path.suffix not in ('.pt','.safetensors','.so','.bin')
        _,pin=file_pin(path);assert pin['sha256']==digest,name;source_bytes+=pin['bytes']
    prep,prepp=read(H/'baseline32k-unsloth-E2B-GRPO32K-sharded-PREP-v12.json')
    proof,proofp=read(H/'baseline32k-unsloth-E2B-GRPO32K-sharded-CPUproof-v12.json')
    _,workerp=file_pin(H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v12.py')
    assert proof['passed'] and proof['worker']['sha256']==prep['worker']['sha256']==workerp['sha256']
    basis=r['functional_observer_basis'];assert basis['candidate_worker_sha256']==workerp['sha256']
    assert basis['unused_metadata_route_CPUproof_sha256']==proofp['sha256'] and basis['guard_AST_sha256']==proof['new_guard_AST_sha256']
    assert basis['actual_probe_guard_AST_sha256']==proof['old_probe_guard_AST_sha256'] and basis['compiled_opaque_kernel_internal_residency_qualified'] is False
    profile=r['generation_profile'];assert profile['profiler_source_sha256']=='2e7e248cba6f46787aeb693cd3fb82a1328936dc37e41be86a8e490ea1051eb9'
    assert all(profile[k] is False for k in ('record_shapes','profile_memory','with_stack','with_flops'))
    assert profile['activities']==['CUDA'] and profile['skip_returned_calls']==2 and len(profile['calls'])<=8
    trace=RESULT.parent/'generation-first-training.trace.json';_,tracep=file_pin(trace)
    assert tracep['bytes']==profile['trace_bytes']
    functional=q['exit_code']==0 and c['passed'] and r['passed'] and r['actual_global_step']==2 and r['verified_genuine_GRPO_updates']>=1
    occupied=[row for call in r['sequence_occupancy'] for row in call['rows']]
    bridge_states=[c['copied_runtime_before_create'],c['copied_runtime_before_start']]
    assert all(x['current21sources_hashmatched'] and x['full_payload_immutability'] is None and not x['new_install'] for x in bridge_states)
    layer_map={k:v for k,v in r['model_hf_device_map'].items() if 'language_model.layers.' in k}
    groups={}
    for row in r['placement_audits'][0]['parameters']:
        name=row['name']
        role='decoder_layers' if 'language_model.layers.' in name else ('PLE' if any(x in name for x in ('embed_tokens_per_layer','per_layer_model_projection','per_layer_projection_norm')) else ('audio' if 'audio' in name else ('vision' if 'vision' in name else 'head_embedding_or_other')))
        key=role+'@'+row['device'];group=groups.setdefault(key,dict(parameter_records=0,reported_bytes=0,trainable_records=0))
        group['parameter_records']+=1;group['reported_bytes']+=row['bytes'];group['trainable_records']+=int(row['trainable'])
    decoder_placement=dict(hf_decoder_layer_map=layer_map,reported_parameter_groups=groups,scope='All35 decoderlayers maplogical0; seconddevice parameterpresence includesPLE/audio, not proofdecoderbodysharding. Reportedbytes not measuredweighttraffic; per-layertraceclockjoin notearned.')
    report=dict(schema='baseline32k_unsloth_E2B_copy_profile_closed_readout_v12',created_UTC=datetime.now(timezone.utc).isoformat(),status='PASS_FUNCTIONAL_PILOT_PROFILE_ACCEPTANCE_FAIL' if functional and not profile['trace_accepted'] else 'CLOSED_SCOPED_RESULT',evidence=dict(queue=qp,parent=cp,reference=rp,job=jp,launch=lp,admission=app,worker=workerp,PREP=prepp,CPUproof=proofp),source_join=dict(all_pins_match=True,count=len(job['source_sha256']),bytes=source_bytes),allocation=dict(physical_GPUs=[3,4],UUIDs=launch['uuids'],CPU_ids=launch['cores'],boot_id=launch['boot_id'],kind='diagnostic',fresh_GPUavailability_checked=False),native_outcome=dict(functional_passed=functional,worker_passed=r['passed'],parent_passed=c['passed'],queue_exit=q['exit_code'],stage=r['stage'],error=r.get('error'),actual_global_step=r['actual_global_step'],audited_genuine_GRPO_updates=r['verified_genuine_GRPO_updates'],steps=r['steps'],optimizer_calls=r.get('actual_optimizer_calls'),unknown_update_coverage=r.get('unknown_update_coverage_count')),generation_profile_capture=dict(metadata=profile,binding=r.get('generation_profile_binding'),trace=tracep,declared_acceptance_bytes=16*2**20,accepted=profile['trace_accepted'],native_generation_returned=all(x['status']=='returned' for x in r['generation']),native_training_continued=functional,scope='Entire retained oversize trace is diagnostic only; profileracceptanceFAIL does not change actualnativefunctionalPASS, no shrinkingrerun.'),decoder_placement=decoder_placement,native_generation=r['generation'],actual_sequence_occupancy=r['sequence_occupancy'],context=dict(combined_cap=32768,natural_actual_max_combined=max(x['combined_tokens'] for x in occupied),natural_actual_mean_combined=sum(x['combined_tokens'] for x in occupied)/len(occupied),full_context_occupancy_qualified=False),native_boundary_counts=r['functional_boundary_guard']['counts'],opaque_internals_qualified=False,checkpoint_metadata=[dict(label=x['label'],global_step=x['global_step'],seconds=x['seconds'],files=x['files'],scope=x['scope']) for x in r['checkpoints']],heldout_probes=r['heldout'],cleanup=dict(removed=c.get('owned_consumer_removed'),container_state=c['container_state'],error=c.get('cleanup_error')),copied_runtime=bridge_states,durable_storage=c['durable_storage'],bounded_timing=dict(queue_seconds=q['wall_seconds'],parent_seconds=c['seconds'],worker_seconds=r['seconds'],training_loop_seconds=r['training_wall_seconds'],scope='Concurrentdiagnostic hostwalls with observers/setup/checkpoints. No isolation/speedup/energy claim.'),qualification=dict(numerical_wholepipeline=None,pilot_training_quality=None,broader_quality=None,sustained600s_32K_MFU=None,HBM_bandwidth=None,qualified_PCIe_wire_bandwidth=None,board_energy=None,best_promotion=False),next_action='CPUstreamparse retained warmed8call trace, then choose next inference scheduling/caching hypothesis from actual kernel/copy/host scopes. Keep originalobjective and actualcontext occupancy; do notreruntraining toreduce trace size.',audit=dict(CPU43=True,RAM_limit_MiB=1536,GPU_framework_Docker_network_queue_Git_calls=0,model_tensor_payload_reads=0))
    with OUT.open('x') as file:json.dump(report,file,indent=2);file.write('\n')
    print(json.dumps(dict(status=report['status'],output=file_pin(OUT)[1])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--read',action='store_true')
    if p.parse_args().read:run()
    else:print('{"default_off":true,"GPU_framework_Docker_calls":0}')
