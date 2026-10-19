"""Bounded fresh original-native two-update quality control on GPUs0–5."""
import argparse
from pathlib import Path
from types import FunctionType
import uuid

try:
    from . import large_sft_fresh_native_quality_worker as worker
    from . import large_sft_fresh_model as fresh
except ImportError:
    import large_sft_fresh_native_quality_worker as worker
    import large_sft_fresh_model as fresh

base=worker.base


def validate_plan(plan):
    worker.bounded_plan(plan)
    assert plan['updates']==2 and plan['native_default_allocator'] is True
    assert plan['cost']==dict(worker_seconds=1200,controller_seconds=1260,host_max_ram_gib=192,
        allocator_bytes={str(rank):22*2**30 for rank in range(6)})
    assert plan['root_admission']['admitted'] is True
    attempt=plan['root_admission']['attempt_id'];assert uuid.UUID(hex=attempt).hex==attempt
    assert Path(plan['queue_directory']).name==Path(plan['artifact_directory']).name==plan['job_label']
    assert Path(plan['queue_directory']).parent.name=='jobs'
    for name in ('fresh_fixture','quality_qualification_user_decision','native_quality_cost_review'):
        record=plan[name];assert plan['source_sha256'][record['path']]==record['sha256']==base.sha(record['path'])
    fixture=fresh.reference(plan['fresh_fixture']);assert plan['inputs']==plan['fresh_fixture']['path']
    assert fixture['model']=='31b' and fixture['context_cap']==32768 and fixture['global_target_tokens']==2027
    assert [len(row['input_ids']) for row in fixture['examples']]==plan['operation']['actual_tokens']
    assert sum(len(row['input_ids'])-row['loss_start'] for row in fixture['examples'])==2027
    decision=fresh.reference(plan['quality_qualification_user_decision'])
    assert decision['user_answer']==fresh.protocol.ANSWER and decision['prospective_policy']==dict.fromkeys(fresh.protocol.POLICY_KEYS,True)
    audit=fresh.reference(plan['matched_initial_adapter_CPU_audit'])
    for name in ('native_initializer','metadata'):
        record=audit[name];assert plan['source_sha256'][record['path']]==record['sha256']==base.sha(record['path'])
    assert audit['native_initializer']['path']==str(base.ROOT/'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py')
    review=fresh.reference(plan['native_quality_cost_review'])
    assert review['schema']=='large_sft_fresh_native_quality_cost_review_v1'
    assert review['job_label']==plan['job_label'] and review['seed']==plan['seed'] and review['measured_updates']==2
    assert review['worker_seconds']==1200 and review['controller_seconds']==1260 and review['queue_seconds']==1290
    assert review['host_GiB']==192 and review['Torch_allocator_GiB_each']==22 and review['queue_GPU_cap_GiB_each']==24
    assert review['exclusive_GPUs']==list(range(6))
    assert review['admit_one_original_native_control'] and review['original_training_arithmetic_unchanged']
    assert isinstance(review['why_cheaper_evidence_is_insufficient'],str) and review['why_cheaper_evidence_is_insufficient'].strip()
    control=review['closed_candidate_control'];assert plan['source_sha256'][control['path']]==control['sha256']==base.sha(control['path'])
    proof=fresh.reference(control);assert proof['passed'] and proof['full_model_memory_admitted_for_this_short_run']
    fresh.parent.parent.diagnostics.verify_checkpoint(plan['checkpoint_identity'])
    assert plan['expected_checkpoint_layer_scalar_sha256']=='995836889d863ebc75fdbbceb759b611aeadc9e3799a72c6a5b29015719fe180'
    return plan


cleanup_ranks=FunctionType(fresh.cleanup_ranks.__code__,{**fresh.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
controller=FunctionType(base.controller.__code__,{**vars(base),'validate_plan':validate_plan,'ENTRY':Path(__file__).absolute()},'controller')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--rank',action='store_true');args=parser.parse_args()
    path=args.plan.absolute()
    if args.rank:return worker.worker(validate_plan(base.read(path)),args.output)
    try:return controller(path,args.output)
    finally:cleanup_ranks(args.output,path)


if __name__=='__main__':main()
