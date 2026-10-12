"""Closed stock continuation metadata only: separate restored33 from new67, never tensor payloads."""
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import time

H=Path(__file__).resolve().parent;ROOT=H.parents[2];B=ROOT/'benchmarks/results/training_perf'
LABEL='baseline32k-unsloth-GRPO-reference-v6';JOB=B/'gpu_queue/jobs'/LABEL;DURABLE=B/LABEL
OUT=H/'baseline32k-unsloth-GRPO-reference-closed-readout-v6.json'
HELPER=H/'baseline32k-unsloth-GRPO-reference-readout-v5.py'
HELPER_SHA='10e5ad7a4fde35d34988adc8c4258ba74e10ad4a1679598933e4e57db1196407'


def read(path,cap=2**20):
    before=path.stat();assert before.st_size<=cap
    raw=path.read_bytes();after=path.stat()
    assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
    return raw,dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def select(row,keys):return {key:row.get(key) for key in keys}


def main():
    began=time.monotonic();assert not OUT.exists()
    raw,helper_ref=read(HELPER);assert helper_ref['sha256']==HELPER_SHA
    spec=importlib.util.spec_from_file_location('_closed_metadata_summary_helpers5',HELPER)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    finite=helper.finite;distribution=helper.distribution
    raw,queue_ref=read(JOB/'receipt.json');queue=json.loads(raw)
    raw,parent_ref=read(JOB/'worker/controller.json');parent=json.loads(raw)
    raw,inside_ref=read(DURABLE/'reference.json');inside=json.loads(raw)
    assert queue['exit_code']==0 and queue['reason']=='completed' and queue['timed_out'] is False
    assert parent['passed'] is True and parent['exit_code']==0 and parent['owned_consumer_removed'] is True
    assert parent['reference_receipt_sha256']==inside_ref['sha256']
    assert inside['closed'] is True and inside['passed'] is True and inside['stage']=='complete'
    assert inside['schema']=='baseline32k_unsloth_GRPO_reference_continuation_actual_v5'
    source_refs=[]
    for name,digest in [('baseline32k-unsloth-GRPO-reference-worker-v5.py','f23a476185c20c7bc6b716ee11e53a1599124f78b729394a1e571283eef39a3e'),
        ('baseline32k-unsloth-GRPO-reference-controller-v6.py','f4ef37989963512544f8d67fb73cf377cffecb9d00971fa80cb018cf3c3ec6e6')]:
        raw,item=read(H/name);assert item['sha256']==digest;source_refs.append(item)
    continuation=inside['continuation'];steps=inside['steps'];losses=inside['loss_inputs'];groups=inside['reward_groups']
    assert continuation['boundary_step']==continuation['restored_global_step']==33
    assert continuation['restore_identity_verified'] is True and continuation['RNG_restore_verified'] is True
    assert continuation['standard_GRPO_window_alignment_verified'] is True and continuation['completed_microsteps']==66
    assert continuation['original_generation_window_microsteps']==2
    assert continuation['new_callback_count']==len(steps)==inside['actual_optimizer_calls']==67
    assert [row['step'] for row in steps]==list(range(34,101))
    assert inside['actual_global_step']==parent['actual_global_step']==100
    assert len(losses)==134 and len(groups)==len(inside['generation'])==len(inside['rollouts'])==67
    args=inside['effective_GRPOConfig_after_trainer']
    assert args['max_steps']==100 and args['num_generations']==2 and args['gradient_accumulation_steps']==2
    assert args['loss_type']=='bnpo' and args['optim']=='adamw_8bit' and args['seed']==3407
    assert args['beta']==.001 and inside['default_max_context']==4096
    origin_path=B/'baseline32k-unsloth-GRPO-reference-v5/reference.json'
    raw,origin_ref=read(origin_path);origin=json.loads(raw)
    assert origin_ref['sha256']==continuation['origin_receipt_SHA256']
    assert origin['closed'] is True and origin['actual_global_step']==33
    assert [row['step'] for row in origin['steps']]==list(range(1,34))
    audited=[]
    for row in steps:
        assert finite(row['wall_seconds']) and row['wall_seconds']>0
        if row['parameter_audit_performed'] is not True:continue
        actual=bool(row['finite_gradients'] and row['finite_parameters'] and row['actual_nonzero_GRPO_signal']
            and finite(row['gradient_norm']) and row['gradient_norm']>0 and finite(row['parameter_delta_L2']) and row['parameter_delta_L2']>0
            and row['changed_parameter_coordinates']>0 and any(finite(x) and x>0 for x in row['learning_rates']))
        assert actual==row['genuine_effective_update'];audited.append(row)
    genuine=sum(row['genuine_effective_update'] is True for row in audited)
    assert genuine==inside['verified_genuine_GRPO_updates']==parent['verified_genuine_GRPO_updates']==2
    assert [row['step'] for row in audited]==[34,100]
    active=0;prompts=0;per_step=[]
    for index,row in enumerate(steps):
        micro=losses[index*2:index*2+2]
        assert len(micro)==2 and all(x['coverage_known'] and x['finite_advantages'] for x in micro)
        assert all(x['current_reward_group_index']==index for x in micro)
        token_count=sum(x['active_completion_tokens'] for x in micro);prompt_count=sum(x['prompt_tokens'] for x in micro)
        active+=token_count;prompts+=prompt_count
        per_step.append(dict(step=row['step'],started_UTC=row['started_UTC'],closed_UTC=row['closed_UTC'],wall_seconds=row['wall_seconds'],
            learning_rates=row['learning_rates'],active_learner_completion_tokens=token_count,learner_prompt_tokens=prompt_count,
            parameter_audit_performed=row['parameter_audit_performed'],genuine_effective_update=row['genuine_effective_update']))
    assert active==inside['useful_active_completion_tokens']==106956 and prompts==inside['actual_prompt_tokens']==8576
    for row in groups:
        values=row['components'];assert set(values)=={'function_works','no_cheating','correctness_check','speed_check'}
        assert all(len(v)==2 and all(finite(x) for x in v) for v in values.values())
        totals=[sum(v[index] for v in values.values()) for index in range(2)]
        assert totals==row['total_rewards'] and row['population_std']==abs(totals[0]-totals[1])/2
    def reward_stats(rows):
        return dict(groups=len(rows),total_reward_mean=distribution([x for row in rows for x in row['total_rewards']])['mean'],
            group_population_std=distribution([row['population_std'] for row in rows]),
            components={name:distribution([x for row in rows for x in row['components'][name]]) for name in rows[0]['components']},
            nonzero_variance_groups=sum(row['population_std']>0 for row in rows))
    held=[]
    for row in inside['heldout']:
        held.append(dict(label=row['label'],passed=row['passed'],completion_sha256=row['completion_sha256'],output_tokens=row['output_tokens'],
            seconds=row['seconds'],RNG_restored=row['RNG_restored'],actual_rng_equal=row['actual_rng_equal'],
            matrices=[select(x,('seed','n','A_sha256','B_sha256','amax','mse','tolerance','passed')) for x in row['matrices']]))
    assert [row['label'] for row in held]==['before','after']
    first,last=held
    assert [select(x,('seed','n','A_sha256','B_sha256')) for x in first['matrices']]==[select(x,('seed','n','A_sha256','B_sha256')) for x in last['matrices']]
    assert first['completion_sha256']==continuation['previous_before_heldout'][0]['completion_sha256']
    training=inside['training_wall_seconds'];assert finite(training) and training>0
    assert continuation['actual_new_training_wall_seconds']==training
    assert continuation['actual_new_updates_per_training_wall_second']==67/training
    checkpoints=helper.checkpoint_metadata(DURABLE,inside)
    assert [row['step'] for row in checkpoints]==[40,60,80,100]
    assert all(all(x['file_exists'] and x['stat_matches_record'] for x in row['files']) for row in checkpoints)
    assert checkpoints[-1]['label']=='final' and checkpoints[-1]['initial_full_adapter_present'] is True
    telemetry_path=JOB/'worker/telemetry.csv';telemetry=helper.telemetry(telemetry_path)
    telemetry_ref=read(telemetry_path,8*2**20)[1]
    phase={name:distribution([row.get(key) for row in inside[name]]) for name,key in [('generation','host_call_seconds'),('rollouts','host_call_seconds'),
        ('training_calls','host_call_seconds'),('loss_inputs','host_call_seconds'),('steps','wall_seconds')]}
    result=dict(schema='baseline32k_unsloth_GRPO_reference_closed_continuation_readout_v6',passed_readout=True,
        created_UTC=datetime.now(timezone.utc).isoformat(),evidence=[queue_ref,parent_ref,inside_ref,origin_ref,helper_ref,telemetry_ref,*source_refs,read(Path(__file__).resolve())[1]],
        outcome=dict(queue_exit_code=0,worker_passed=True,worker_closed=True,terminal_stage='complete',parent_passed=True,owned_consumer_removed=True,
            restored_step=33,new_completed_steps=67,terminal_global_step=100,first_audited_genuine_update_step=34,
            audited_genuine_update_steps=[34,100],audited_genuine_update_lower_bound=2,unmeasured_parameter_update_callbacks=65,
            final_trained_adapter_retained=True,original_source_and_checkpoint_payloads_unchanged=True),
        continuation=select(continuation,('manifest_SHA256','origin_receipt_SHA256','boundary_step','checkpoint_label','boundary_kind','restore_identity_verified',
            'RNG_restore_verified','RNG_advanced_by_interrupted_generation','standard_GRPO_window_alignment_verified','completed_microsteps',
            'original_generation_window_microsteps','exact_mid_step_or_random_trajectory_resume','GRPO_buffer_resume','identity_scope')),
        arithmetic_scope_checks=dict(callbacks_contiguous_34_through100=True,new_steps67_not100_rate_numerator=True,
            two_loss_microbatches_per_actual_new_callback=True,all_actual_reward_component_sums_and_population_variances_match=True,
            active_learner_token_sums_match_worker=True,all_parameter_audits_rederived_from_positiveLR_finite_nonzero_gradient_and_actual_delta=True,
            all_new_checkpoint_file_sizes_match_retained_records_not_payload_rehash=True),
        cohort=dict(context_cap=4096,model='E2B localBF16 with official readonly sidecars',LoRA_rank=32,LoRA_alpha=64,
            library_cohort=inside['library_cohort'],runtime_full_lock_SHA256=inside['runtime_gate']['full_hash_lock_sha256'],
            num_generations=2,loss_type='bnpo',optimizer='adamw_8bit',effective_GRPOConfig=args,
            scope='Separate official matrix notebook objective; fixed repeatedprompt/seed3407. Native SWE rewards/q gates and32K cohorts remain distinct.'),
        new_segment_timing=dict(training_wall_seconds=training,whole_worker_seconds=inside['seconds'],whole_parent_seconds=parent['seconds'],
            queue_wall_seconds=queue['wall_seconds'],new_callbacks_per_training_second=67/training,training_seconds_per_new_callback=training/67,
            new_callback_wall_distribution=phase['steps'],phase_host_intervals=phase,
            checkpoint_writer_fsync_seconds_inside_training=sum(row['writer_and_fsync_seconds'] for row in checkpoints if row['periodic_boundary_in_training']),
            raw_trainer_metrics=inside['trainer_metrics'],raw_configured100_throughput_rates_are_not_actual_new67_rates=True,
            scope='Concurrent actual new67 segment only. Nested phase sums cannot be added, and measured stepwall precedes periodiccheckpoint writes. Restored33 wall is not stitched into a continuous100-step or600s comparison.'),
        tokens=dict(actual_loss_microbatches=134,active_learner_completion_mask_tokens=active,learner_prompt_mask_tokens=prompts,
            returned_generation_calls=67,generated_output_token_slots=sum(row['output_token_slots'] for row in inside['generation']),
            generated_prompt_slots=sum(row['prompt_slots'] for row in inside['generation']),generated_EOS_filtered_tokens=None,
            scope='Lossmask sums are actual learner passes; returned generation slots includeEOS/padding and may not equal generatedusefulwork. No doublecounted usefulFLOPs or cache/replay assumptions.'),
        genuine_update_audits=audited,per_step_completed_intervals=per_step,
        reward_learning=dict(new67=reward_stats(groups),first10_new=reward_stats(groups[:10]),last10_new=reward_stats(groups[-10:]),
            initial10_prior_segment=reward_stats(origin['reward_groups'][:10]),
            interpretation='Observed originalreward changes combine correctness and CPUbenchmark timing; groupvariance/learningcurve are not causal convergence proof. Preserve componentmeans and heldout results; no reward changes or fabricatedadvantage.'),
        heldout=held,heldout_interpretation='Identical fixed8x8/16x16 matrices beforeoriginalsegment and aftertotal100. Bothprobes retain onepass/onefail with identical observederrors; broad quality and convergence unknown.',
        checkpoints=checkpoints,scoped_telemetry=telemetry,
        qualification=dict(functional_completed_schedule_and_audited_updates=True,exact_uninterrupted_random_trajectory=False,isolated_performance=False,
            sustained600s_and_each_minute=False,numerical_accuracy=False,broad_quality=False,convergence=False,native_actual_q=False,combined32K=False,
            useful_MFU=None,DRAM_byte_bandwidth=None,qualified_PCIe_P2P_bandwidth=None,fullsix_energy=None,time_to_equivalent_quality=None),
        independent_execution=dict(CPU=45,max_RAM_GiB=2,framework_GPU_Docker_AP_queue_Git_network_model_tensor_DSO_calls=0,
            metadata_only=True,seconds=time.monotonic()-began,maximum_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    raw=json.dumps(result,indent=2,allow_nan=False)+'\n';assert len(raw.encode())<=128*2**10
    with OUT.open('x') as stream:stream.write(raw)
    print(json.dumps(dict(path=str(OUT),bytes=len(raw.encode()),sha256=hashlib.sha256(raw.encode()).hexdigest(),new_completed_steps=67,
        audited_genuine_update_steps=[34,100],training_wall_seconds=training)))


if __name__=='__main__':main()
