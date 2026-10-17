"""Prospective canonical pipeline pilot under the user's quality protocol.

Keep the original operation admission, objective, finite checks, clip/Adam,
warm reset and two measured updates. Record native norm/loss trajectories as
diagnostics. This pilot establishes neither FP64 nor held-out qualification.
"""
import argparse
import inspect
import json
import math
from pathlib import Path
import sys
from types import FunctionType

try:
    from . import large_sft_checkpoint_scalar_pipeline as parent
    from . import large_sft_token_pipeline_readout as audit
except ImportError:
    import large_sft_checkpoint_scalar_pipeline as parent
    import large_sft_token_pipeline_readout as audit

base=parent.original.base
ANSWER='Use fixed FP64 checks plus matched held-out quality across seeds; retain trajectory failures as diagnostics (Recommended)'
POLICY_KEYS=(
    'original_per_operation_FP64_tolerances_and_semantic_checks_unchanged',
    'masked_objective_quantization_LoRA_optimizer_clipping_and_batch_unchanged',
    'native_norm_and_loss_trajectory_differences_retained_as_diagnostics',
    'finite_gradients_losses_and_actual_updates_required',
    'matched_common_native_heldout_quality_required','multiple_seeds_required',
    'whole_job_time_energy_to_equivalent_quality_required',
    'sustained600_common_window_and_all10windows_required',
)
REPLACEMENTS=[
    ("                if abs(norm-reference)/reference>.05 or (repetition==0 and abs(norm-plan['first_gradient_reference'])/plan['first_gradient_reference']>.05):\n"
     "                    _retain_failed_gate(locals())\n"
     "                assert abs(norm-reference)/reference<=.05,'Unchanged prospective gradient trajectory gate'\n"
     "                assert repetition or abs(norm-plan['first_gradient_reference'])/plan['first_gradient_reference']<=.05\n",
     "                _record_trajectory(locals())\n"
     "                before_update_digest=digest()\n",1),
    ('                optimizer.step();dist.barrier();torch.cuda.synchronize();stopped=time.monotonic()',
     '                optimizer.step();_record_optimizer(locals());dist.barrier();torch.cuda.synchronize();stopped=time.monotonic()',1),
]


def validate_plan(plan):
    checked=parent.validate_plan(plan)
    record=plan['quality_qualification_user_decision']
    assert base.sha(record['path'])==record['sha256']
    decision=base.read(record['path'])
    assert decision['schema']=='large_sft_quality_qualification_user_decision_v1'
    assert decision['user_answer']==ANSWER and decision['historical_failed_gates_not_rewritten'] is True
    assert decision['prospective_policy']==dict.fromkeys(POLICY_KEYS,True)
    assert plan['trajectory_diagnostics_only'] is True
    return checked


def record_trajectory(namespace):
    norm,reference=namespace['norm'],namespace['reference']
    assert math.isfinite(norm) and norm>0 and math.isfinite(reference) and reference>0
    first=namespace['plan']['first_gradient_reference']
    namespace['report'].setdefault('gradient_trajectory_diagnostics',[]).append(dict(
        repetition=namespace['repetition'],actual_norm=norm,reference_norm=reference,
        relative_error=abs(norm-reference)/reference,original_limit=.05,
        original_gate_passed=abs(norm-reference)/reference<=.05,
        original_first_reference=first,original_first_gate_passed=abs(norm-first)/first<=.05,
        diagnostic_only=True))
    namespace['report']['quality_qualification_user_decision']=namespace['plan']['quality_qualification_user_decision']


def record_optimizer(namespace):
    torch=namespace['torch'];parameters=namespace['parameters'];optimizer=namespace['optimizer']
    for p in parameters:
        assert bool(torch.isfinite(p).all()),'Nonfinite adapter after Adam'
        state=optimizer.state[p]
        assert all(bool(torch.isfinite(state[key]).all()) for key in ('exp_avg','exp_avg_sq')),'Nonfinite Adam moment'
        assert int(state['step'])==max(1,namespace['repetition'])
    after=namespace['digest']()
    assert after!=namespace['before_update_digest'],'Adam did not change adapter bytes'
    namespace['report'].setdefault('optimizer_update_evidence',[]).append(dict(
        repetition=namespace['repetition'],before_sha256=namespace['before_update_digest'],after_sha256=after,
        finite_adapters_and_Adam_moments=True,parameters=len(parameters),actual_adapter_bytes_changed=True))


def source():
    return parent.original.parent.layers.stage.fast.local.attention.replace(parent.source(),REPLACEMENTS)


_scope={**parent.rank_main.__globals__,'_record_trajectory':record_trajectory,'_record_optimizer':record_optimizer}
exec(compile(source(),__file__+':prospective_user_quality_protocol','exec'),_scope)
rank_main=_scope['rank_main']
_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=parent.launch.normalized_main(_main,__file__)


def check_trajectory(plan,result,row,repetition):
    reference=plan['reference_gradient_norms'][repetition]
    assert row['reference_grad_norm']==reference
    norm=row['adapter_grad_norm'];assert math.isfinite(norm) and norm>0
    record=result['gradient_trajectory_diagnostics'][repetition]
    assert record['repetition']==repetition and record['actual_norm']==norm and record['reference_norm']==reference
    assert record['relative_error']==abs(norm-reference)/reference and record['original_limit']==.05
    assert record['original_gate_passed']==(record['relative_error']<=.05) and record['diagnostic_only'] is True


_audit_source=parent.original.parent.layers.stage.fast.local.attention.replace(inspect.getsource(audit.validate_results),[
    ("            assert row['reference_grad_norm']==reference and abs(row['adapter_grad_norm']-reference)/reference<=.05",
     '            check_trajectory(plan,result,row,repetition)',1),
])
_audit_scope={**vars(audit),'check_trajectory':check_trajectory}
exec(compile(_audit_source,__file__+':retain_original_resource_and_work_audit','exec'),_audit_scope)


def validate_results(plan,results):
    validate_plan(plan)
    report=_audit_scope['validate_results'](plan,results)
    for result in results:
        proof=result['checkpoint_layer_scalars']
        assert proof['layers']==60 and proof['all_checkpoint_scalar_bytes']
        assert proof['sha256']==plan['expected_checkpoint_layer_scalar_sha256']
        assert result['quality_qualification_user_decision']==plan['quality_qualification_user_decision']
        assert len(result['optimizer_update_evidence'])==len(result['gradient_trajectory_diagnostics'])==3
        for repetition,record in enumerate(result['optimizer_update_evidence']):
            assert record['repetition']==repetition and record['parameters']==220
            assert record['finite_adapters_and_Adam_moments'] and record['actual_adapter_bytes_changed']
            assert record['before_sha256']!=record['after_sha256']
    for repetition in range(3):
        for field in ('before_sha256','after_sha256'):
            assert len({r['optimizer_update_evidence'][repetition][field] for r in results})==1
    assert plan['reference_loss_relative_tolerance']==.05
    expected=plan['reference_global_loss_contributions']
    assert len(expected)==3 and all(len(row)==6 for row in expected)
    losses=[]
    for repetition,row in enumerate(results[5]['rows']):
        for document,(actual,reference) in enumerate(zip(row['global_loss_contributions'],expected[repetition])):
            assert math.isfinite(actual) and actual>=0 and math.isfinite(reference) and reference>0
            error=abs(actual-reference)/reference
            losses.append(dict(repetition=repetition,document=document,actual=actual,reference=reference,
                relative_error=error,original_limit=.05,original_gate_passed=error<=.05,diagnostic_only=True))
    return {**report,'masked_document_loss_trajectory_diagnostics':losses,
        'gradient_trajectory_diagnostics':results[0]['gradient_trajectory_diagnostics'],
        'canonical_checkpoint_scale_rank_proofs':6,'all3_actual_updates_finite_and_identical_across_ranks':True}


def readout(directory):
    function=FunctionType(parent.losses.readout.__code__,{**vars(parent.losses),'validate_results':validate_results},'readout')
    report=function(directory)
    report.update(schema='large_sft_prospective_quality_protocol_pipeline_pilot_readout_v1',
        scope=__doc__,training_quality_qualified=False,numerical_qualified=False,sustained600s_qualified=False)
    return report


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
