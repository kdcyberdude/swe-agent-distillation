"""Read only closed metadata from native-stop/full-module large7; no tensor or framework imports."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;ROOT=H.parents[2];B=ROOT/'benchmarks/results/training_perf'
LABEL='baseline32k-unsloth-large-GRPO32K-sharded-v7'
JOB=B/'gpu_queue/jobs'/LABEL;WORK=B/LABEL
OUT=H/'baseline32k-unsloth-large-parallel-readout-v7.json'


def read(path,cap=2**20):
    before=path.stat();assert before.st_size<=cap
    raw=path.read_bytes();after=path.stat()
    assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
    return raw,dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def select(value,keys):return {key:value.get(key) for key in keys}


def main():
    assert not OUT.exists()
    raw,queue_ref=read(JOB/'receipt.json');queue=json.loads(raw)
    assert queue['reason']=='completed' and isinstance(queue['exit_code'],int)
    raw,parent_ref=read(JOB/'worker/controller.json');parent=json.loads(raw)
    raw,worker_ref=read(WORK/'reference.json',32*2**20);worker=json.loads(raw)
    assert worker['closed'] is True and parent['reference_receipt_sha256']==worker_ref['sha256']
    assert queue['exit_code']==(0 if parent['passed'] else 1)
    source=read(H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v5.py')[1]
    assert source['sha256']=='e13719e50911341235ea8379cacf5198622fe5739e6329513dfb7a7b18d24057'
    preflight=worker.get('native_stop_binding_preflight',[])
    binding=bool(len(preflight)==3 and all(row['all_equal'] and all(row['signature_components_equal'].values()) for row in preflight))
    stops=worker.get('native_stop_contract',{});calls=stops.get('calls',[])
    for call in calls:
        if call['status']!='returned':continue
        for row in call['rows']:
            if row['first_native_stop_index'] is not None:
                assert row['first_native_stop_index']==row['completion_tokens']-1
                assert row['native_stop_token'] in (1,106,50) and row['truncated'] is False
    functional=bool(queue['exit_code']==0 and parent['passed'] and worker['passed'] and worker.get('actual_global_step')==2
        and worker['verified_genuine_GRPO_updates']>=1 and parent.get('owned_consumer_removed'))
    placements=[]
    for row in worker.get('placement_audits',[]):
        devices=sorted({p['device'] for p in row['parameters']})
        sizes={device:sum(p['bytes'] for p in row['parameters'] if p['device']==device) for device in devices}
        placements.append(dict(label=row['label'],actual_parameter_CUDA_indices=row.get('actual_parameter_CUDA_indices'),
            parameter_device_bytes=sizes,original_map_present=row.get('actual_hf_device_map_present'),
            original_map_entries=len(row.get('hf_device_map') or {}),tied_embedding_head=row.get('tied_embedding_head'),
            optimizer_tensor_count=len(row.get('optimizer_tensors',[]))))
    rejected=worker.get('rejected_saved_tensor_metadata')
    error=worker.get('error');stage=worker['stage']
    if functional:
        decision=dict(first_failure=None,next_decision='Functional2 is earned. Root may prepare a separate fresh sustained600s/ten-minute-window baseline with actual token/pass/cache witnesses; this concurrent two-step result does not qualify performance or convergence.')
    elif rejected:
        decision=dict(first_failure='Strict saved-floating-activation CUDA residency guard',
            next_decision='Classify this actual first metadata/stack producer against pinned sources. Preserve rejection. Any constant specialization or device correction requires a separate numerical operation screen before training integration; no arbitrary CPU-tensor exemption.')
    elif not binding:
        decision=dict(first_failure='Native-stop binding before generation',
            next_decision='Inspect retained signature-component diagnostics and full generated module/source identity before another model load; preserve exact raw signature gate.')
    else:
        decision=dict(first_failure=error or 'Worker functional criterion failed; inspect retained phase/callback evidence',
            next_decision='Choose the next bounded diagnostic from actual terminal phase/error/token evidence. No blind same generation retry or assumption that EOS correction alone proves learner qualification.')
    phases={name:[select(row,('step','status','started_UTC','closed_UTC','wall_seconds','host_call_seconds','error',
        'requested_EOS','requested_PAD_config','requested_PAD_kwarg','batch_rows','prompt_slots','output_token_slots','slots_not_EOS_filtered'))
        for row in worker.get(name,[])] for name in ('generation','single_turn_calls','rollouts','training_calls')}
    record=dict(schema='baseline32k_unsloth_large_parallel_closed_readout_v7',created_UTC=datetime.now(timezone.utc).isoformat(),passed_readout=True,
        evidence=[queue_ref,parent_ref,worker_ref,source,read(H/'baseline32k-unsloth-large-GRPO32K-sharded-controller-v7.py')[1],
            read(H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v5.json')[1],read(Path(__file__).resolve())[1]],
        actual_outcome=dict(label=LABEL,outer_exit_code=queue['exit_code'],consumer_exit_code=parent.get('exit_code'),
            worker_passed=worker['passed'],closed=True,stage=stage,error=error,parent_error=parent.get('error'),
            parent_seconds=parent.get('seconds'),worker_seconds=worker.get('seconds'),actual_global_step=worker.get('actual_global_step'),
            callback_count=len(worker['steps']),verified_genuine_GRPO_updates=worker['verified_genuine_GRPO_updates'],
            actual_CPU_ids=worker.get('actual_CPU_ids'),owned_consumer_removed=parent.get('owned_consumer_removed'),cleanup_error=parent.get('cleanup_error')),
        actual_full_module_signature_gate_passed=binding,native_stop_binding_preflight=preflight,
        native_stop_contract=select(stops,('native_stop_ids','native_PAD','original_scalar_trainer_EOS','original_tokenizer_EOS','original_tokenizer_PAD','calls')),
        actual_placement=placements,actual_packed_audits=[select(row,('label','packed_module_count')) for row in worker.get('packed_audits',[])],
        actual_runtime_versions=worker.get('runtime_identity',{}).get('actual_versions'),
        first_rejected_saved_tensor_metadata=rejected,genuine_update_evidence=worker['steps'],
        reward_groups=[select(row,('components','population_std','total_rewards','coverage_known')) for row in worker['reward_groups']],
        loss_inputs=[select(row,('coverage_known','finite_advantages','nonzero_advantages','advantage_values','active_completion_tokens','prompt_tokens','completion_slots','host_call_seconds')) for row in worker['loss_inputs']],
        phase_intervals=phases,heldout=worker.get('heldout'),
        checkpoints=[select(row,('label','global_step','seconds','adapter_tensor_bytes','optimizer_rng_tensor_bytes','initial_full_adapter_present')) for row in worker.get('checkpoints',[])],
        causal_decision=decision,
        scope='Actual103/TF5.8 native packedQAT/r32alpha64/G2/combined32768 cap/100-step schedule stopped2. PhysicalGPU0,1,5 concurrent with independent stock/small work. Metadata-only closed readout; no native/ref rerun. Returned crop counts are EOS-inclusive; generated slots include padding. Actual short occupancy does not prove32K fit.',
        unknown=dict(cache_class=None,KV_shapes=None,peer_wire_traffic=None,useful_MFU=None,DRAM_bandwidth=None,PCIe_bandwidth=None,board_energy=None),
        qualification=dict(functional_two_callbacks_and_genuine_update=functional,numerical=False,training_quality=False,convergence=False,sustained600s=False,isolated_speed=False),
        execution=dict(CPU=45,max_RAM_GiB=2,framework_GPU_Docker_AP_queue_Git_network_model_tensor_DSO_calls=0,metadata_only=True))
    raw=json.dumps(record,indent=2,allow_nan=False)+'\n';assert len(raw.encode())<=128*2**10
    with OUT.open('x') as stream:stream.write(raw)
    print(json.dumps(dict(path=str(OUT),bytes=len(raw.encode()),sha256=hashlib.sha256(raw.encode()).hexdigest(),functional=functional)))


if __name__=='__main__':main()
