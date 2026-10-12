"""Closed-only metadata joins; native learning PASS and profile acceptance FAIL separate."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import time

H=Path(__file__).resolve().parent;ROOT=H.parents[2];B=ROOT/'benchmarks/results/training_perf'
LABEL='baseline32k-unsloth-large-copy-profile-v14';JOB=B/'gpu_queue/jobs'/LABEL;DURABLE=B/LABEL
OUT=H/'baseline32k-unsloth-large-copy-profile-closed-readout-v14.json'

def pin(path,*,decode=False,cap=64*2**20):
    path=Path(path);before=path.stat();assert before.st_size<=cap
    digest=hashlib.sha256();chunks=[]
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):
            digest.update(block)
            if decode:chunks.append(block)
    after=path.stat();signature=lambda s:[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
    assert signature(before)==signature(after),'Retained evidence changed'
    ref=dict(path=str(path),bytes=after.st_size,sha256=digest.hexdigest(),stat=signature(after))
    return json.loads(b''.join(chunks)) if decode else None,ref

def select(row,keys):return {key:row.get(key) for key in keys}

def profile_summary(profile):
    snapshots={};columns=('module_training','quant_state_present','quant_state_training','layout','bits','dtype','fast_cache_is_None')
    for name,snapshot in profile.get('quant_state_snapshots',{}).items():
        counts=Counter(tuple(row.get(k) for k in columns) for row in snapshot['modules'])
        snapshots[name]=dict(module_count=snapshot['module_count'],grad_enabled=snapshot['grad_enabled'],
            histogram=[dict(state=list(key),count=value) for key,value in counts.items()],columns=list(columns))
    calls=[]
    for row in profile['calls']:
        calls.append(dict(**select(row,('start_ns','end_ns','native_return_ordinal','input_shapes','cache_class','offloading')),
                          cache_layer_class_counts=dict(Counter(row.get('cache_layer_classes') or []))))
    return dict(state=select(profile,('attempted','capture_attempted','warmup_returns','skip_returned_calls','active','disabled',
        'restored','inner_forward_restored','maximum_calls','soft_stop_seconds','profiler_stop_confirmed','backend_cleanup_status',
        'trace_exported','trace_accepted','trace_bytes','profiling_status','errors','activities','record_shapes','profile_memory','with_stack','with_flops')),
        calls=calls,cached_INT4_state=snapshots,
        scope='Eight actual one-token decode calls after2native returns, CUDA-only diagnostic. No host-to-CUDA clock map or kernel route inferred from cached Python slots.')

def run():
    began=time.monotonic();assert os.sched_getaffinity(0)=={45} and not OUT.exists()
    resource.setrlimit(resource.RLIMIT_AS,(1800*2**20,1800*2**20))
    queue,qr=pin(JOB/'receipt.json',decode=True);parent,pr=pin(JOB/'worker/controller.json',decode=True)
    worker,wr=pin(DURABLE/'reference.json',decode=True,cap=32*2**20)
    job,jr=pin(JOB/'job.json',decode=True);launch,lr=pin(JOB/'launch.json',decode=True)
    ap_path=H/'baseline32k-unsloth-large-copy-profile-admitted-v14.json';ap,ar=pin(ap_path,decode=True)
    assert queue['label']==job['label']==LABEL and job['gpus']==queue['gpus']==[0,1,5]
    assert queue['reason']=='completed' and not queue['timed_out'] and worker['closed'] is True
    assert job['kind']=='diagnostic' and job['timeout_seconds']==1000 and job['cpu_threads']==4
    assert launch['job_sha256']==parent['queue_ingress']['job_sha256']==jr['sha256']
    assert launch['source_sha256']==job['source_sha256'] and launch['pid']==parent['queue_ingress']['actual_launch_pid']
    assert launch['boot_id']==ap['boot_id'] and launch['uuids']==ap['GPU_UUIDs'] and launch['cores']==parent['actual_CPU_cores']
    assert parent['queue_ingress']['all_requested_locks_held'] and parent['queue_ingress']['requested_lock_count']==4
    assert parent['root_admission_sha256']==ar['sha256'] and parent['reference_receipt_sha256']==wr['sha256']
    assert parent['durable_output']==str(DURABLE.resolve())
    total_sources=0
    for name,digest in job['source_sha256'].items():
        path=Path(name);assert path.suffix in ('.py','.json','.txt','.cpp','.jinja')
        _,current=pin(path);assert current['sha256']==digest,name
        _,archived=pin(JOB/'sources'/digest);assert archived['sha256']==digest,name
        total_sources+=current['bytes']
    wp=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v11.py';_,source=pin(wp)
    assert source['sha256']=='3c44fcfb43d6eef22dcdef0d1d2ee1f918181fe2e11cc05c5bee1aceeb8f1fe7'
    proof,proofref=pin(H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v11.json',decode=True)
    prep,prepref=pin(H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v11.json',decode=True)
    _,controllerref=pin(H/'baseline32k-unsloth-large-copy-profile-controller-v14.py')
    assert proof['passed'] and proof['worker']['sha256']==prep['worker']['sha256']==source['sha256']
    assert proofref['sha256']=='b51a45781caeb9ccff58b0b2365569b105159983c019e8e9cbc9db7fb2049dce'
    basis=worker['functional_observer_basis']
    assert basis['candidate_worker_sha256']==source['sha256'] and basis['unused_metadata_route_CPUproof_sha256']==proofref['sha256']
    assert basis['guard_AST_sha256']==proof['new_guard_AST_sha256']=='cbedee1910dc0ae9208918989c50540ca8df8fe0f49037602d59df9167a24f44'
    assert basis['actual_probe_guard_AST_sha256']==proof['old_probe_guard_AST_sha256']=='95d784d4dc06c60fc18fc8e1b1374662cfe51b1c47f807c2d2e356709e35e134'
    assert basis['compiled_opaque_kernel_internal_residency_qualified'] is False
    roles=worker['functional_boundary_guard']['counts'];scopes=worker['computational_guard_scopes']
    functional=bool(queue['exit_code']==0 and parent['passed'] and worker['passed'] and worker['actual_global_step']==2
        and worker['verified_genuine_GRPO_updates']>=1 and parent['owned_consumer_removed'] and not parent.get('cleanup_error'))
    assert functional and scopes['model_forward_calls']>0 and scopes['restored'] is True
    assert all(roles.get(name,0)>0 for name in ('forward_inputs','forward_outputs','saved_gradient','backward_inputs','backward_outputs'))
    head=worker['head_only_float_specialization'];assert head['configuration_restored'] and head['original_helper_restored'] and head['exception_calls']==0
    stops=worker['native_stop_contract'];assert stops['native_stop_ids']==[1,106,50] and stops['native_PAD']==0
    assert stops['original_scalar_trainer_EOS']==stops['original_tokenizer_EOS']==1
    assert len(worker['native_stop_binding_preflight'])==3 and all(row['all_equal'] for row in worker['native_stop_binding_preflight'])
    assert all(row['packed_module_count']==410 for row in worker['packed_audits'])
    genuine=[row for row in worker['steps'] if row.get('genuine_effective_update') is True]
    assert genuine and all(row['finite_gradients'] and row['finite_parameters'] and row['gradient_norm']>0
        and max(row['learning_rates'])>0 and row['parameter_delta_L2']>0 and row['changed_parameter_coordinates']>0 for row in genuine)
    loss=worker['loss_inputs'];assert all(row['coverage_known'] and row['finite_advantages'] and row['nonzero_advantages'] for row in loss)
    profile=worker['generation_profile'];assert profile['activities']==['CUDA'] and profile['warmup_returns']==2 and len(profile['calls'])==8
    assert all(row['input_shapes']['inputs_embeds']==[2,1,5376] for row in profile['calls'])
    assert profile['profiler_stop_confirmed'] and profile['restored'] and profile['inner_forward_restored'] and profile['trace_exported']
    assert profile['profiling_status']=='FAIL' and profile['trace_accepted'] is False
    assert all(not row['fatal_CUDA_or_bound_error'] for row in profile['errors'])
    _,trace=pin(DURABLE/'generation-first-training.trace.json',cap=128*2**20)
    assert trace['bytes']==profile['trace_bytes']>16*2**20
    checkpoints=[]
    for row in worker['checkpoints']:
        files=[]
        for item in row['files']:
            rel=Path(item['path']);assert not rel.is_absolute() and '..' not in rel.parts
            path=DURABLE/rel;st=path.stat();assert st.st_size==item['bytes'] and st.st_size<=1126*2**20
            files.append(dict(path=str(path),bytes=st.st_size,worker_recorded_sha256=item['sha256'],
                current_stat=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns],payload_rehashed=False))
        checkpoints.append(dict(**select(row,('label','global_step','adapter_tensor_bytes','optimizer_rng_tensor_bytes','initial_full_adapter_present','seconds')),files=files))
    assert sum(item['bytes'] for row in checkpoints for item in row['files'])<=2*2**30
    placements=[]
    for row in worker['placement_audits']:
        states=row.get('optimizer_tensors',[]);devices={p['device'] for p in row['parameters']}
        placements.append(dict(**select(row,('label','actual_parameter_CUDA_indices','actual_hf_device_map_present','tied_embedding_head')),
            parameter_device_bytes={device:sum(p['bytes'] for p in row['parameters'] if p['device']==device) for device in sorted(devices)},
            optimizer_state_devices=sorted({p['device'] for p in states}),optimizer_tensor_count=len(states),
            permitted_CPU_step_scalar_count=sum(p.get('CPU_step_scalar') is True for p in states)))
    occupancy=worker['sequence_occupancy'];occupied=[row for call in occupancy for row in call['rows']]
    bridges=[parent['copied_runtime_before_create'],parent['copied_runtime_before_start']]
    assert all(row['current21sources_hashmatched'] and not row['new_install'] and row['full_payload_immutability'] is None for row in bridges)
    report=dict(schema='baseline32k_unsloth_large_copy_profile_closed_readout_v14',created_UTC=datetime.now(timezone.utc).isoformat(),
        status='PASS_FUNCTIONAL_PILOT_PROFILE_ACCEPTANCE_FAIL',passed_readout=True,
        evidence=dict(queue=qr,parent=pr,reference=wr,job=jr,launch=lr,admission=ar,worker=source,controller=controllerref,PREP=prepref,CPUproof=proofref),
        source_join=dict(all_current_and_archived_pins_match=True,count=len(job['source_sha256']),bytes=total_sources),
        allocation=dict(physical_GPUs=[0,1,5],UUIDs=launch['uuids'],CPU_ids=launch['cores'],boot_id=launch['boot_id'],kind='diagnostic'),
        native_outcome=dict(functional_passed=functional,queue_exit=queue['exit_code'],parent_passed=parent['passed'],worker_passed=worker['passed'],
            actual_global_step=worker['actual_global_step'],audited_genuine_GRPO_updates=worker['verified_genuine_GRPO_updates'],
            steps=worker['steps'],optimizer_calls=worker.get('actual_optimizer_calls'),stage=worker['stage'],error=worker.get('error')),
        generation_profile_capture=dict(metadata=profile_summary(profile),binding=worker['generation_profile_binding'],trace=trace,
            declared_acceptance_bytes=16*2**20,accepted=False,native_training_continued=True,
            scope='Original acceptance FAIL retained; full untruncated trace is available for separate CPU diagnosis. Native GRPO functional PASS remains earned.'),
        native_generation=[select(row,('status','requested_EOS','requested_PAD_config','requested_PAD_kwarg','host_call_seconds','batch_rows','prompt_slots','output_token_slots','slots_not_EOS_filtered')) for row in worker['generation']],
        actual_sequence_occupancy=occupancy,context=dict(combined_cap=32768,natural_actual_max_combined=max(row['combined_tokens'] for row in occupied),
            learner_active_completion_mask_tokens=sum(row['active_completion_tokens'] for row in loss),learner_prompt_mask_tokens=sum(row['prompt_tokens'] for row in loss),
            generated_slots=sum(row['output_token_slots'] for row in worker['generation'] if row.get('status')=='returned'),full_32K_occupancy_qualified=False),
        actual_runtime_placement=placements,actual_packed_counts=[select(row,('label','packed_module_count')) for row in worker['packed_audits']],
        native_boundary_counts=roles,scoped_model_guard=scopes,head_specialization=head,
        native_STOP_contract=select(stops,('native_stop_ids','native_PAD','original_scalar_trainer_EOS','original_tokenizer_EOS','mask_truncated_completions',
            'original_method_source_SHA256','original_wrapper_source_SHA256','original_class_cells_preserved','original_restore_training_wrapper_preserved')),
        functional_basis=basis,learner_loss_inputs=[select(row,('coverage_known','nonzero_advantages','finite_advantages','advantage_values',
            'active_completion_tokens','prompt_tokens','completion_slots','host_call_seconds')) for row in loss],
        rewards=[select(row,('components','total_rewards','population_std','coverage_known','completion_sha256')) for row in worker['reward_groups']],
        gradient_flow_audit=worker['gradient_audit'],checkpoint_metadata=checkpoints,
        checkpoint_scope='Worker-recorded file SHAs plus stable current metadata only; tensor payloads not read/rehashed. Initial checkpoint has hashes/RNG, no full initial adapter. Original output2GiB/file1126MiB preserved.',
        heldout_probes=worker['heldout'],cleanup=dict(removed=parent['owned_consumer_removed'],container_state=parent['container_state'],error=parent.get('cleanup_error')),
        copied_runtime=bridges,durable_storage=parent['durable_storage'],observed_output_bytes=parent['observed_output_bytes'],observed_private_cache_bytes=parent['observed_private_cache_bytes'],
        bounded_timing=dict(queue_seconds=queue['wall_seconds'],parent_seconds=parent['seconds'],worker_seconds=worker['seconds'],
            training_loop_seconds=worker.get('training_wall_seconds'),scope='Concurrent diagnostic host walls with setup/reward/compiler/profile/checkpoint/audit overhead. Not isolated speed or energy-to-quality.'),
        qualification=dict(numerical_wholepipeline=False,quality=False,convergence=False,full_32K_fit=False,sustained600s=False,MFU=None,DRAM_bandwidth=None,PCIe_wire_bandwidth=None,board_energy=None),
        next_action='Stream the already-earned warmed8call CUDA trace and map actual ordinals/UUIDs, kernel unions/gaps and packed branch names. No retraining or trace truncation to rescue acceptance.',
        execution=dict(CPU=45,max_RAM_GiB=2,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            GPU_framework_DSO_Docker_AP_queue_network_Git_model_tensor_payload_calls=0))
    encoded=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode();assert len(encoded)<=256*2**10
    OUT.write_bytes(encoded)
    print(json.dumps(dict(output=str(OUT),sha256=hashlib.sha256(encoded).hexdigest(),bytes=len(encoded),
        functional=functional,genuine_updates=worker['verified_genuine_GRPO_updates'],trace_acceptance=False,seconds=report['execution']['seconds'])))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--read',action='store_true')
    if parser.parse_args().read:run()
    else:print('{"default_off":true,"GPU_framework_Docker_calls":0}')
