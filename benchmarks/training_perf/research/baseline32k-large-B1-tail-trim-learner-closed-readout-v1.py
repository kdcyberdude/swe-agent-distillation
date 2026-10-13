"""Closed-only native B1 loss/backward readout; metadata/source inputs only."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
HERE=ROOT/'benchmarks/training_perf/research'
LABEL='baseline32k-large-B1-tail-trim-learner-v1'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
PINS={}


def stable(path,cap=8*2**20):
    path=Path(path);before=path.stat();assert before.st_size<=cap
    raw=path.read_bytes();after=path.stat()
    signature=lambda s:[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
    assert signature(before)==signature(after),str(path)
    PINS[str(path)]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),stat=signature(after))
    return raw


def readout():
    queue=json.loads(stable(JOB/'receipt.json'));assert queue['label']==LABEL and queue['finished_utc'] and queue['exit_code']==0
    parent=json.loads(stable(JOB/'worker/controller.json'))
    assert parent['passed'] is True and parent['closed'] is True and parent['owned_consumer_removed'] is True
    terminal=parent['container_state'];assert terminal['Running'] is False and terminal['Pid']==0 and terminal['ExitCode']==0 and terminal['OOMKilled'] is False
    raw_job=stable(JOB/'job.json');job=json.loads(raw_job);launch=json.loads(stable(JOB/'launch.json'))
    assert launch['job_sha256']==hashlib.sha256(raw_job).hexdigest()==parent['queue_ingress']['job_sha256']
    assert launch['source_sha256']==job['source_sha256'] and launch['pid']==parent['queue_ingress']['actual_launch_pid']
    assert parent['queue_ingress']['all_requested_locks_held'] and parent['queue_ingress']['requested_lock_count']==7
    assert job['gpus']==list(range(6)) and job['kind']=='diagnostic' and job['timeout_seconds']==700
    ap_path=HERE/'baseline32k-large-B1-tail-trim-learner-admitted-v1.json';raw_ap=stable(ap_path);ap=json.loads(raw_ap)
    assert hashlib.sha256(raw_ap).hexdigest()==parent['root_admission_sha256']==job['source_sha256'][str(ap_path)]
    assert ap['GPU_UUIDs']==launch['uuids'] and ap['boot_id']==launch['boot_id']
    durable=Path(parent['durable_output']);assert durable==Path(ap['durable_storage_base'])/LABEL
    raw=stable(durable/'reference.json');native=json.loads(raw)
    assert hashlib.sha256(raw).hexdigest()==parent['reference_receipt_sha256']
    assert native['schema']=='baseline32k_large_B1_tail_trim_learner_actual_v1' and native['passed'] is True and native['closed'] is True
    assert native['native_loss_finite'] is True and native['nonzero_actual_gradient'] is True
    assert native['diagnostic_no_actor'] is True and native['diagnostic_no_optimizer'] is True and native['actual_optimizer_calls']==0
    assert native['verified_genuine_GRPO_updates']==0 and not native['steps'] and not native['generation'] and not native['reward_groups']
    trim=native['native_completion_tail_trim']
    assert trim['original_completion_width']==165 and trim['active_completion_width']==156 and trim['removed_inactive_PAD0']==9
    assert trim['original_num_items_in_batch']==1221 and trim['original_prompt_advantage_scalar_objects_preserved'] and trim['completion_views_share_original_storage']
    trace=native['learner_memory_trace'];assert trace['closed'] is True and trace['observer_mode']=='original'
    rows=[json.loads(line) for line in stable(durable/'work/learner-memory.jsonl').splitlines()]
    assert len(rows)==trace['events']==936 and [x['event'] for x in rows]==list(range(936))
    assert rows[-1]['stage']=='native_backward_returned'
    frontiers={name:next(x for x in rows if x['stage']==name) for name in ('native_learner_begin','native_compute_loss_returned','native_backward_returned')}
    t0,t1,t2=[frontiers[x]['monotonic_ns'] for x in ('native_learner_begin','native_compute_loss_returned','native_backward_returned')]
    assert t0<t1<t2
    memory=[]
    for device,uuid in enumerate(ap['GPU_UUIDs']):
        observations=[(row,next(m for m in row['memory'] if m['CUDA_index']==device)) for row in rows]
        assert all(m['GPU_UUID']==uuid for _,m in observations)
        memory.append(dict(physical_GPU=device,UUID=uuid,
            max_reported_Torch_allocated_bytes=max(m['max_allocated_bytes'] for _,m in observations),
            max_reported_Torch_reserved_bytes=max(m['max_reserved_bytes'] for _,m in observations),
            max_observed_current_allocated_bytes=max(m['allocated_bytes'] for _,m in observations),
            max_observed_current_reserved_bytes=max(m['reserved_bytes'] for _,m in observations)))
    source_snapshots=[]
    paths=[HERE/('baseline32k-large-B1-tail-trim-learner-'+x+'-v1.py') for x in ('worker','controller','CPUproof','PREP-build')]
    paths.extend([HERE/'rl32k_baseline_audit_20261012/native_completion_tail_trim_PREP_v1/trim.py',
        HERE/'rl32k_baseline_audit_20261012/large_learner_memory_diagnostic_PREP_v2/support.py',
        HERE/'baseline32k-native-tail-trim-attention-closed-readout-v2.json',ap_path])
    for path in paths:
        raw=stable(path);digest=hashlib.sha256(raw).hexdigest();assert job['source_sha256'][str(path)]==digest
        snapshot=JOB/'sources'/digest;assert stable(snapshot)==raw
        source_snapshots.append(dict(original_path=str(path),snapshot_path=str(snapshot),sha256=digest))
    gradients=native['gradient_audit'];assert len(gradients['LoRA_parameter_gradients'])==6
    assert all(x['finite'] and x['L2']>0 for key in ('LoRA_parameter_gradients','decoder_input_gradients') for x in gradients[key])
    assert native['computational_guard_scopes']['restored'] is True
    checkpoint_metadata=[]
    for checkpoint in native['checkpoints']:
        assert checkpoint['label']=='initial' and checkpoint['initial_full_adapter_present'] is False
        for item in checkpoint['files']:
            path=durable/item['path'];assert path.stat().st_size==item['bytes']
            if path.suffix=='.json':assert hashlib.sha256(stable(path)).hexdigest()==item['sha256']
        checkpoint_metadata.append(checkpoint)
    return dict(schema='baseline32k_large_B1_tail_trim_learner_closed_readout_v1',read_UTC=datetime.now(timezone.utc).isoformat(),
        reader_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),CPU_metadata_only=True,
        evidence=PINS,source_snapshots_verified=source_snapshots,
        decision='PASS native B1 reconstructed-input loss/backward capacity. Reuse the already-queued native G8v9 trim pilot to earn original sampled-token correspondence, all8 learner parts and genuine optimizer deltas; no duplicate actor/model probe.',
        queue=dict(exit_code=0,reason=queue['reason'],wall_seconds=queue['wall_seconds'],finished_UTC=queue['finished_utc'],physical_GPUs=list(range(6)),kind='diagnostic'),
        parent=dict(closed=True,passed=True,seconds=parent['seconds'],owned_consumer_removed=True,consumer_id=parent['owned_container_id'],terminal=terminal,
            actual_CPU_cores=parent['actual_CPU_cores'],actual_all7_lease_evidence=parent['queue_ingress'],
            copied_runtime_before_create=parent['copied_runtime_before_create'],copied_runtime_before_start=parent['copied_runtime_before_start'],
            observed_output_bytes=parent['observed_output_bytes'],observed_private_cache_bytes=parent['observed_private_cache_bytes']),
        native=dict(closed=True,passed=True,stage=native['stage'],consumer_seconds=native['seconds'],learner_seconds=native['learner_seconds'],loss=native['loss'],
            finite_loss=True,nonzero_native_gradients=True,native_backward_contract=native['native_backward_contract'],tail_trim=trim,
            represented_packet_sha256=native['packet_sha256'],exact_old_sample_ids=False,reconstructed_from_decoded_text=True,
            raw_actual_global_step=native.get('actual_global_step'),actual_optimizer_calls=0,verified_genuine_GRPO_updates=0,
            actor_calls=0,reward_groups=0,optimizer_created=False,initial_checkpoint_metadata=checkpoint_metadata),
        host_phase_brackets=dict(forward_and_native_loss_seconds=(t1-t0)/1e9,native_backward_plus_existing_synchronize_seconds=(t2-t1)/1e9,
            forward_backward_bracket_seconds=(t2-t0)/1e9,points={k:dict(event=v['event'],host_monotonic_ns=v['monotonic_ns']) for k,v in frontiers.items()},
            scope='Native trace host brackets include original observers/native loss and checkpoint replay; not GPU kernel times or isolated throughput.'),
        per_device_allocator_memory=memory,gradient_flow=gradients,
        computational_guard_scope=native['computational_guard_scopes'],
        qualification=dict(B1_full_native_loss_and_backward_capacity=True,gradient_numerical_accuracy=None,genuine_optimizer_update=False,
            original_actor_behavior_q_correspondence=False,complete_GRPO_cycle=False,training_quality=False,convergence=False,
            comparable_speed_ratio=None,useful_MFU=None,DRAM_bandwidth=None,PCIe_wire_bandwidth=None,board_energy=None),
        limitations=['The successful B1 packet is reconstructed; it is not an earned original G8 actor/reward cycle.',
            'Finite/nonzero gradients establish flow, not highprecision fullmodel VJP equivalence.',
            'Allocator counter peaks and sampled current memory are distinct from physical board/NVML peaks and hardware limits.',
            'Six LoRA gradient devices, five decoder-input hook devices: hooks can see the prior shard before native alignment; no independent GPU failure or CPU-relay inference.',
            'Only initial hash/RNG control exists; no trained adapter/optimizer update checkpoint. RNG archive payload was not read.',
            'No speed ratio against the untrimmed guard-terminated replay; no new tests/GPU runs performed.'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--read',action='store_true')
    if parser.parse_args().read:
        value=readout();output=HERE/'baseline32k-large-B1-tail-trim-learner-closed-readout-v1.json';assert not output.exists()
        output.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(B1_loss_backward_capacity=True,output=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
            loss=value['native']['loss'],learner_seconds=value['native']['learner_seconds'],phase=value['host_phase_brackets'],memory=value['per_device_allocator_memory'])))
    else:print('{"default_off":true,"framework_GPU_Docker_calls":0}')
