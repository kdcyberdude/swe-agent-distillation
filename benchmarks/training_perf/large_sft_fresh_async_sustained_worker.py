"""Same above50 arithmetic and complete diagnostics until common600 coverage.

CPU foundation only: actual observer pilot, bounded controller/counters, closed
runtime audit and matched longer quality remain separate admission requirements.
"""
from types import FunctionType,SimpleNamespace
import time

try:
    from . import large_sft_fresh_async_completion_model as parent
    from . import large_sft_fresh_long_worker as stopping
    from . import large_sft_sustained_progress as progress
except ImportError:
    import large_sft_fresh_async_completion_model as parent
    import large_sft_fresh_long_worker as stopping
    import large_sft_sustained_progress as progress

diagnostic=parent.parent
reference=diagnostic.pilot.parent.parent.parent.reference
native_wrapper=parent.native_execution
native_execute=native_wrapper.__globals__['execute']
native_training=native_execute.__globals__['training']
assert native_training.Overlap is stopping.native_overlap


class Overlap(native_training.Overlap):
    close=stopping.close_native


execute=FunctionType(native_execute.__code__,{**native_execute.__globals__,
    'training':SimpleNamespace(**{**vars(native_training),'Overlap':Overlap})},'make_execution')
native_execution=FunctionType(native_wrapper.__code__,{**native_wrapper.__globals__,'execute':execute},'make_execution')
make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,'native_execution':native_execution},'make_execution')


def initial(scope):
    plan=scope['plan'];audit=reference(plan['matched_initial_adapter_CPU_audit'])
    assert audit['parameters']==220 and audit['adapter_elements']==43827200
    assert audit['seed7_all_six_actual_model_initial_adapters_match'] and audit['seed11_CPU_repeated_bytes_exact']
    assert scope['initial_digest']==audit[f"seed{plan['seed']}_CPU_initial_adapter_sha256"]
    scope['report']['matched_initial_adapter']=dict(seed=plan['seed'],audit=plan['matched_initial_adapter_CPU_audit'],
        all220_initial_adapter_bytes_match=True,initial_adapter_sha256=scope['initial_digest'])


def finish(scope):
    proof=diagnostic.helper(scope).finish();report=scope['report'];already=len(report.get('optimizer_update_evidence',[]))
    diagnostic.apply_records(report,proof['records'][already:])
    expected=scope['repetition']+1;assert 2<=expected<=progress.MAX_UPDATES+1
    assert len(report['optimizer_update_evidence'])==len(report['owned_document_gradients'])==len(report['optimizer_finite_checks'])==expected
    report['async_diagnostics']=proof;report['async_diagnostics_closure_monotonic_ns']=time.monotonic_ns()


SEAMS=[
    ("        report['checkpoint_layer_scalars']=materialize(torch,policy,native,old,rank,stage_index)",
     "        report['checkpoint_layer_scalars']=_materialize(torch,policy,native,old,rank,stage_index,seed=plan['seed'])"),
    ("        initial_digest=digest();report['initial_adapter_sha256']=initial_digest",
     "        initial_digest=digest();report['initial_adapter_sha256']=initial_digest\n        _verify_initial(locals())"),
    ('            for repetition in range(3):','            for repetition in range(21):'),
    (stopping.parent.AFTER,'                reference=_reference(plan,repetition)'),
    ('                del received','                del received\n                if repetition and _completed_update(locals()):break'),
    ('report.update(complete=True,cleanup_complete=True,optimizer_steps=2)',
     'report.update(complete=True,cleanup_complete=True,optimizer_steps=repetition)'),
]


def source():
    original=diagnostic.source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


namespace={**parent.worker.__globals__,'_make_execution':make_execution,'_materialize':stopping.materialize,
    '_verify_initial':initial,'_reference':stopping.reference,'_record_trajectory':stopping.trajectory,
    '_completed_update':progress.completed_update,'_finish_diagnostics':finish,'__doc__':__doc__}
exec(compile(source(),__file__+':unchanged_updates_first_common600_and_all_diagnostics','exec'),namespace)
worker=namespace['rank_main']
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(parent.bound_outer.__code__,{**parent.bound_outer.__globals__,'bound_rank':bound_rank},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_outer':bound_outer},'rank_main')
