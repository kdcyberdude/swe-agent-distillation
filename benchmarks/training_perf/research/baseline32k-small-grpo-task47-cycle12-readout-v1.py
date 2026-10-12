"""Closed scalar task47 cycle reader; no episode/group/tensor payload reads."""
from datetime import datetime,timezone
import hashlib
import importlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-grpo-TRAIN47-fullcycle-v12'
OUTPUT=HERE/'baseline32k-small-grpo-task47-cycle12-readout-v1.json'

def main():
    sources={}
    def small(path):
        path=Path(path);assert path.stat().st_size<=2**20
        before=path.stat();raw=path.read_bytes();after=path.stat()
        assert (before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_size,after.st_mtime_ns,after.st_ctime_ns)
        sources[str(path)]=dict(sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw));return json.loads(raw)
    receipt=small(JOB/'receipt.json');assert receipt['finished_utc'] and receipt['exit_code']==0 and not receipt['timed_out']
    worker=JOB/'worker';parent=small(worker/'full-cycle-parent.json');cycle=parent['cycle']
    assert parent['status']=='full_cycle_pass' and parent['cleanup_errors']==[]
    assert parent['cycle_id']=='baseline32k_small_TRAIN47_K6_20261012_v12'
    update=small(worker/'update/learner-result.json');restore=small(worker/'restore/learner-result.json')
    carry=small(worker/'update/prior-skip-carry.json');closure=small(worker/'counter-closure.json')
    assert cycle['fresh_attempts']==cycle['new_tool_attempts']==6
    attempts=[]
    for index in range(6):
        grade=small(worker/('attempt'+str(index))/'grader-result.json')
        context=small(worker/('attempt'+str(index))/'context_stats.json')
        assert grade['resolved'] is False and grade['pytest_exit_code']==1 and grade['failure_stage']=='pytest' and grade['excluded_tests']==[]
        assert grade['test_targets']==['tests/test_requests.py'] and context['context_errors']==[]
        phase=next(p for p in parent['phases'] if p['phase']=='collector'+str(index))
        assert phase['exit_code']==0
        attempts.append(dict(index=index,seed=731731+index,original_grader=grade,
            reward=0,scope='Original resolved=False reward mapping; earned closed collector, no regrade or episode reroll.',
            collector_seconds=phase['seconds'],context=context))
    audit=update['audit'];zero_skip=(update['optimizer_steps']==0 and update['zero_variance_group'] is True
        and audit['actual_loss_diagnostics']['status']=='zero_variance_skip_no_backward')
    assert zero_skip and cycle['optimizer_steps']==0 and cycle['zero_variance_groups']==1
    assert restore['optimizer_steps']==0 and restore['adam_restored'] and restore['rank_rng_restored'] and restore['fresh_process']
    assert carry['unchanged_native_restore'] and not carry['old_group_retrained'] and not carry['new_group_identity_rebound']
    assert carry['restored_optimizer_steps']==0 and len(carry['consumed_groups_before_new_update'])==4
    assert carry['new_task_id']=='requests_7328' and carry['new_cycle_id']==parent['cycle_id']
    assert carry['new_group_sha256']==audit['prepared_group_sha256']
    adapter=update['adapter_sha256'];assert adapter==restore['adapter_sha256']==carry['prior']['adapter_sha256']==cycle['actor_reload']['adapter_sha256']
    encoded=small(worker/'update/state.json');state={item[1]:item[2] for item in encoded}
    assert state['consumed_groups']==carry['consumed_groups_before_new_update']+[carry['new_group_sha256']]
    optimizer={item[1]:item[2] for item in state['optimizer']};assert optimizer['state']==[]
    reader=importlib.import_module('baseline32k-small-grpo-cycle-readout-v4')
    counters=[reader.counter_summary(record) for record in closure['records']]
    covered={gpu:sum(c['final_summary']['covered_ns'] for c in counters if c.get('gpu')==gpu and 'final_summary' in c)/1e9 for gpu in (0,2)}
    result=dict(schema='baseline32k_small_GRPO_task47_closed_cycle12_readout_v1',refreshed_UTC=datetime.now(timezone.utc).isoformat(),
        task_number=47,instance_id='requests_7328',logical_cycle_id=parent['cycle_id'],outer_closed_exit_code=0,
        operational_cycle_complete=True,original_rewards=[a['reward'] for a in attempts],attempts=attempts,
        optimizer_steps=0,zero_variance_groups=1,genuine_learner_updates=0,original_zero_variance_skip=True,
        learner_useful_loss_forward_backward_FLOPs=0,source_scope='Actual-q clipped-token/offpolicy surrogate; natural episode lengths with32768 combined cap.',
        maximum_observed_context_tokens=max(a['context']['max_observed_context_tokens'] for a in attempts),
        compactor_calls=sum(a['context']['summary_count'] for a in attempts),
        actual_32K_length_workload_proven=False,whole_job_wall_seconds=receipt['wall_seconds'],
        parent_wall_seconds=parent['complete_parent_wall_seconds'],callback_wall_seconds=cycle['complete_wall_seconds'],
        phases=parent['phases'],board_energy=reader.energy(parent),counters=counters,counter_errors=closure['errors'],
        counter_overhead_measured=closure['overhead_measured'],per_card_whole_parent_measured_coverage_lower_bound_pct={str(g):100*s/parent['complete_parent_wall_seconds'] for g,s in covered.items()},
        bandwidth_scope='Covered DRAM intervals only on0/2; uncovered edges/gaps and PCIe totals remain unknown. Reserved1/3/4/5 were unsampled.',
        actual_compute_GPU_allocation=[0,2],exclusive_reserved_GPU_allocation=list(range(6)),GPU6_excluded=True,
        active_allocation_nominal_dense_BF16_TF_s=closure['allocated_dense_BF16_TF_s'],full_six_nominal_dense_BF16_TF_s=closure['full_hardware_dense_BF16_TF_s'],
        correspondence=dict(mean_abs_logprob_error=audit['mean_abs_logprob_error'],max_abs_logprob_error=audit['max_abs_logprob_error'],
            declared_mean_limit=audit['mean_limit'],declared_max_limit=audit['max_limit'],passed=audit['original_correspondence_passed'],
            original_gate_enforced=audit['original_correspondence_gate_enforced'],actual_action_contract_passed=audit['pre_update_action_contract_passed']),
        action_tokens=audit['action_tokens'],acting_calls=audit['acting_calls'],by_rollout=audit['by_rollout'],
        restored_prior_task_numbers=[31,40,43,46],consumed_task_numbers=[31,40,43,46,47],consumed_groups=state['consumed_groups'],
        prior_carry=carry,restored_Adam_and_rank_RNG=True,adapter_sha256=adapter,actual_resume=update['resume'],
        resume_tensor_payload_read=False,whole_cycle_useful_MFU_pct=None,ten_minute_and_each_minute_useful_MFU_pct=None,
        numerical_qualified=False,pilot_quality_qualified=False,broader_quality_qualified=False,qualified_complete_cycle=False,
        qualification_status='No qualified complete-cycle result yet: genuine learner update absent and density correspondence held.',
        speedup_pct=None,GPU_Docker_framework_calls=0,episode_group_model_tensor_payload_bytes_read=0,source_receipts=sources)
    with OUTPUT.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(readout=str(OUTPUT),sha256=hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),bytes=OUTPUT.stat().st_size,
        rewards=result['original_rewards'],updates=0,outer_seconds=result['whole_job_wall_seconds'],parent_seconds=result['parent_wall_seconds'],
        max_density_error=audit['max_abs_logprob_error'],coverage_lower_bound_pct=result['per_card_whole_parent_measured_coverage_lower_bound_pct'])))

if __name__=='__main__':main()
