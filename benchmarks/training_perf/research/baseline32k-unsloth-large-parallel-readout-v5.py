"""Closed-only causal metadata readout for the actual three-card QAT worker3 run."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
B = ROOT/'benchmarks/results/training_perf'
JOB = B/'gpu_queue/jobs/baseline32k-unsloth-large-GRPO32K-sharded-v5'
REF = B/'baseline32k-unsloth-large-GRPO32K-sharded-v5/reference.json'
OUT = H/'baseline32k-unsloth-large-parallel-readout-v5.json'


def read(path, cap=2**20):
    assert path.stat().st_size <= cap
    raw=path.read_bytes()
    return raw,dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def main():
    assert not OUT.exists()
    raw,qr=read(JOB/'receipt.json');queue=json.loads(raw)
    assert queue['reason']=='completed' and isinstance(queue['exit_code'],int)
    raw,pr=read(JOB/'worker/controller.json');parent=json.loads(raw)
    raw,wr=read(REF,32*2**20);worker=json.loads(raw)
    assert worker['closed'] and parent['reference_receipt_sha256']==wr['sha256']
    assert queue['exit_code']==(0 if parent['passed'] else 1)  # Parent CLI status, distinct from consumer timeout124.
    wp=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v3.py'
    worker_source=read(wp)[1]
    assert worker_source['sha256']=='11bc4982ccaa2f3fccdb857636c533c41c98228dcce10e93a37108a9664bf322'
    placement=[]
    for row in worker.get('placement_audits',[]):
        parameters=row['parameters'];buffers=row['buffers']
        counts={};sizes={}
        for item in parameters:
            key=item['device'];counts[key]=counts.get(key,0)+1;sizes[key]=sizes.get(key,0)+item['bytes']
        placement.append(dict(label=row['label'],original_map=row.get('hf_device_map'),
            supplied_map_present=row.get('actual_hf_device_map_present'),actual_parameter_CUDA_indices=row.get('actual_parameter_CUDA_indices'),
            parameter_device_counts=counts,parameter_device_bytes=sizes,
            buffer_device_counts={key:sum(x['device']==key for x in buffers) for key in {x['device'] for x in buffers}},
            tied_embedding_head=row.get('tied_embedding_head'),embedding_device=row.get('embedding_device'),head_device=row.get('head_device'),
            optimizer_tensor_count=len(row.get('optimizer_tensors',[])),
            scope='Actual inventory, including failed audit frontier where retained; does not prove simultaneous compute or all-layer numerical quality.'))
    packed=[dict(label=r['label'],packed_module_count=r['packed_module_count'],
                 module_devices=sorted({p['device'] for m in r['modules'] for p in m['weights'].values()}),
                 original_ignored_dense_module_count=len(r['original_ignored_dense_modules'])) for r in worker.get('packed_audits',[])]
    functional=bool(queue['exit_code']==0 and parent['passed'] and worker['passed'] and worker.get('actual_global_step')==2
        and worker['verified_genuine_GRPO_updates']>=1 and parent.get('owned_consumer_removed'))
    phase_rows={k:[{name:r.get(name) for name in ('step','started_UTC','closed_UTC','wall_seconds','host_call_seconds','status',
                    'prompt_slots','output_token_slots','slots_not_EOS_filtered','sequence_occupancy','effective_EOS','effective_PAD')} for r in worker.get(k,[])]
                for k in ('generation','single_turn_calls','rollouts','training_calls')}
    record=dict(schema='baseline32k_unsloth_large_parallel_readout_v5',created_UTC=datetime.now(timezone.utc).isoformat(),passed_readout=True,
        evidence=[qr,pr,wr,worker_source,read(H/'baseline32k-unsloth-large-GRPO32K-sharded-controller-v5.py')[1],
                  read(H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v3.json')[1],read(Path(__file__).resolve())[1]],
        actual_outcome=dict(label=JOB.name,outer_exit_code=queue['exit_code'],consumer_exit_code=parent.get('exit_code'),worker_passed=worker['passed'],closed=True,
            stage=worker['stage'],error=worker.get('error'),traceback=worker.get('traceback'),parent_error=parent.get('error'),
            parent_seconds=parent['seconds'],worker_seconds=worker['seconds'],actual_global_step=worker.get('actual_global_step'),
            optimizer_callback_count=len(worker['steps']),verified_genuine_GRPO_updates=worker['verified_genuine_GRPO_updates'],
            actual_CPU_ids=worker.get('actual_CPU_ids'),owned_consumer_removed=parent.get('owned_consumer_removed'),cleanup_error=parent.get('cleanup_error')),
        actual_runtime_versions=worker.get('runtime_identity',{}).get('actual_versions'),actual_hardware=worker.get('hardware'),
        actual_placement=placement,actual_runtime_packed_audits=packed,
        genuine_update_evidence=worker['steps'],actual_gradient_audit=worker.get('gradient_audit'),
        effective_GRPOConfig=worker.get('effective_GRPOConfig_after_trainer'),
        actual_reward_groups=[dict(components=g.get('components'),population_std=g.get('population_std'),total_rewards=g.get('total_rewards'),coverage_known=g.get('coverage_known')) for g in worker['reward_groups']],
        actual_loss_inputs=[{k:r.get(k) for k in ('coverage_known','finite_advantages','nonzero_advantages','advantage_values','active_completion_tokens','prompt_tokens','completion_slots','host_call_seconds')} for r in worker['loss_inputs']],
        completed_phase_metadata=phase_rows,heldout=worker.get('heldout'),
        actual_functional_complete_GRPO_cycle=functional,
        causal_decision=dict(first_failure='Actual consumer900s timeout interrupts first generation before reward/learner.',
            evidence='Terminal traceback is HFgenerate → Gemma4 attention o_proj → LoRA addmm; no observedOOM. Entered generation envelope has no returned IDs.',
            next_hypothesis='Audit coherent native EOS set[1,106,50] versus effective trainerEOS1 and Unsloth PAD kwarg precedence across generation, first-stop cropping and truncated-completion masks. Source mismatch is established by independent audit, but emitted106/50 and its contribution to this timeout are unknown.',
            next_bounded_decision='A separately source-proved matched stopping/token-accounting diagnostic can test the native EOS/PAD contract while retaining original prompts/seeds/r32/G2/rewards/32768cap and no fabricatedadvantage. Root chooses/dispatches only afterallmask sites and actualsuppliedpad semantics match.',
            no_cache_arithmetic_fix_or_blind_same_retry=True),
        retained_scope='Three-card native-QAT functional screen in actual103/TF5.8 with unchanged matrix rewards/r32alpha64/G2/100schedule stopped2 and combined32768 cap. Runs alongside root-owned stock/small jobs: wall times are concurrent diagnostic scopes, not isolated performance. Slot counts are not useful token counts.',
        unknowns=dict(actual_cache_class=None,actual_KV_shapes=None,measured_PCIe_payload_bytes=None,
            useful_MFU=None,DRAM_bandwidth=None,PCIe_bandwidth=None,full_context_32K_fit=None),
        conditional_cache_predictions=dict(full_history_G2_32768_bytes=59055800320,rolling_G2_32768_bytes=7046430720,
            scope='Source geometry assumptions only; no actual cache witness or physical limit inference.'),
        qualification=dict(functional= functional,numerical=False,training_quality=False,broader_convergence=False,sustained600s=False,isolated_speedup=False),
        independent_execution=dict(CPU=45,framework_GPU_Docker_AP_queue_Git_network_model_tensor_DSO_payload_calls=0,metadata_only=True))
    raw=json.dumps(record,indent=2,allow_nan=False)+'\n';OUT.write_text(raw)
    print(json.dumps(dict(path=str(OUT),bytes=len(raw.encode()),sha256=hashlib.sha256(raw.encode()).hexdigest(),functional= functional)))


if __name__=='__main__':main()
