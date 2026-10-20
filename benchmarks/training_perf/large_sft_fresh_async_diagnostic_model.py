"""Current two-card training arithmetic with bounded background diagnostics.

Preserve all per-update finite checks, before/after adapter SHA witnesses and
owned-gradient files. Current-stream pinned copies replace blocking CPU copies;
hashing and persistence finish on a bounded worker before successful closure.
"""
import inspect
from pathlib import Path
import time
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_GPU24_VJP_model as pilot
    from . import large_sft_async_diagnostics as diagnostics
except ImportError:
    import large_sft_fresh_GPU24_VJP_model as pilot
    import large_sft_async_diagnostics as diagnostics

base=pilot.base
ACTIVE={}
FAILED=[]


def apply_records(report,records):
    for record in records:
        repetition=record['repetition'];finite=report['optimizer_finite_checks'][repetition]
        assert finite['repetition']==repetition and finite['parameters']==220 and finite['finite_adapters_and_Adam_moments']
        values=report.setdefault('optimizer_update_evidence',[]);assert len(values)==repetition
        values.append({**record['adapter_byte_evidence'],'finite_adapters_and_Adam_moments':True})
        report.setdefault('owned_document_gradients',[]).append(record['owned_document_gradients'])


def helper(scope):
    if 'helper' not in ACTIVE:
        ACTIVE['helper']=diagnostics.Diagnostics(scope['torch'],scope['rank'],scope['parameters'],scope['send'])
    return ACTIVE['helper']


def poll(scope):
    if 'helper' in ACTIVE:apply_records(scope['report'],ACTIVE['helper'].drain())


def before(scope):
    poll(scope)
    return helper(scope).before(scope['parameters'],scope['repetition'])


def after(scope):
    report=scope['report'];repetition=scope['repetition']
    checks=report.setdefault('optimizer_finite_checks',[]);assert len(checks)==repetition
    checks.append(dict(repetition=repetition,parameters=len(scope['parameters']),finite_adapters_and_Adam_moments=True,
        expected_Adam_step=max(1,repetition)))
    helper(scope).after(scope['before_update_snapshot'],scope['parameters'])


def capture_owned(scope,path,entries):
    records=helper(scope).submit(scope['before_update_snapshot'],scope['send'],path,entries)
    apply_records(scope['report'],records)


def finish(scope):
    proof=helper(scope).finish();report=scope['report'];already=len(report.get('optimizer_update_evidence',[]))
    apply_records(report,proof['records'][already:])
    assert len(report['optimizer_update_evidence'])==len(report['owned_document_gradients'])==len(report['optimizer_finite_checks'])==3
    report['async_diagnostics']=proof
    report['async_diagnostics_closure_monotonic_ns']=time.monotonic_ns()


raw_optimizer=pilot.parent.raw_record_optimizer
OPTIMIZER_TAIL=inspect.getsource(raw_optimizer).split("    after=namespace['digest']()",1)[1]
OPTIMIZER_BEFORE="    after=namespace['digest']()"+OPTIMIZER_TAIL
OPTIMIZER_AFTER='    _capture_after(namespace)\n'


def optimizer_source():
    original=inspect.getsource(raw_optimizer);assert original.count(OPTIMIZER_BEFORE)==1
    changed=original.replace(OPTIMIZER_BEFORE,OPTIMIZER_AFTER,1)
    assert changed.replace(OPTIMIZER_AFTER,OPTIMIZER_BEFORE,1)==original
    return changed


namespace={**raw_optimizer.__globals__,'_capture_after':after}
exec(compile(optimizer_source(),__file__+':unchanged_finite_and_Adam_checks_then_ordered_snapshot','exec'),namespace)
record_optimizer=namespace['record_optimizer']
raw_profile=pilot.worker.__globals__['_record_stage_profile']
inner_profile=raw_profile.__globals__['parent'].record_profile
PROFILE_BEFORE="""    from safetensors.torch import save_file
    path=scope['output']/f"rank{scope['rank']}.rep{scope['repetition']}.owned_document_gradients.safetensors"
    entries=[row for row in scope['description']['entries'] if row['owner']==scope['rank']]
    save_file(dict(owned_document_gradients=scope['send'].detach().cpu().contiguous()),str(path),
        metadata=dict(entries=json.dumps(entries,sort_keys=True),scope='BF16 owned per-document sums before original native AVG'))
    scope['report'].setdefault('owned_document_gradients',[]).append(dict(repetition=scope['repetition'],path=str(path),sha256=base.sha(path)))
"""
PROFILE_AFTER="""    path=scope['output']/f"rank{scope['rank']}.rep{scope['repetition']}.owned_document_gradients.safetensors"
    entries=[row for row in scope['description']['entries'] if row['owner']==scope['rank']]
    _capture_owned(scope,path,entries)
"""


def profile_source():
    original=inspect.getsource(inner_profile);assert original.count(PROFILE_BEFORE)==1
    changed=original.replace(PROFILE_BEFORE,PROFILE_AFTER,1)
    assert changed.replace(PROFILE_AFTER,PROFILE_BEFORE,1)==original
    return changed


namespace={**inner_profile.__globals__,'_capture_owned':capture_owned}
exec(compile(profile_source(),__file__+':same_service_collect_and_owned_metadata_async_persistence','exec'),namespace)
record_profile=FunctionType(raw_profile.__code__,{**raw_profile.__globals__,'parent':SimpleNamespace(record_profile=namespace['record_profile'])},'record_profile')
SEAMS=[("before_update_digest=_timed_digest(locals(),'before')","before_update_snapshot=_capture_before(locals())"),
    ('            for repetition in range(3):','            for repetition in range(3):\n                _poll_diagnostics(locals())'),
    ('        report.update(complete=True,cleanup_complete=True,optimizer_steps=2)',
     '        _finish_diagnostics(locals())\n        report.update(complete=True,cleanup_complete=True,optimizer_steps=2)')]


def source():
    original=pilot.parent.source();changed=original
    for before_value,after_value in SEAMS:
        assert changed.count(before_value)==1;changed=changed.replace(before_value,after_value,1)
    inverse=changed
    for before_value,after_value in reversed(SEAMS):inverse=inverse.replace(after_value,before_value,1)
    assert inverse==original
    return changed


namespace={**pilot.worker.__globals__,'_capture_before':before,'_record_optimizer':record_optimizer,'_record_stage_profile':record_profile,
    '_poll_diagnostics':poll,'_finish_diagnostics':finish,'__doc__':__doc__}
exec(compile(source(),__file__+':unchanged_training_with_event_gated_diagnostics','exec'),namespace)
worker=namespace['rank_main']
owned_rank=FunctionType(pilot.owned_rank.__code__,{**pilot.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(pilot.bound_rank.__code__,{**pilot.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(pilot.rank_main.__code__,{**pilot.rank_main.__globals__,'bound_rank':bound_rank},'rank_main')


def rank_main(plan,output):
    assert not ACTIVE
    try:return bound_outer(plan,output)
    except BaseException:
        if 'helper' in ACTIVE:FAILED.append(ACTIVE['helper'])
        raise
    finally:ACTIVE.clear()


METADATA={'async_control_plan','async_control_readout','async_diagnostic_witness','async_diagnostic_policy'}
IDENTITY={'schema','job_label','plan_path','queue_directory','artifact_directory','source_sha256','decision'}


def validate_plan(plan):
    reference=pilot.parent.parent.parent.reference
    previous=reference(plan['async_control_plan']);pilot.validate_plan(previous)
    allowed=IDENTITY|METADATA
    assert set(plan)-set(previous)<=allowed
    assert all(plan.get(key)==value for key,value in previous.items() if key not in allowed),'Async diagnostics must preserve training arithmetic and resource bounds'
    assert plan['async_diagnostic_policy']=='two_pinned_slots_current_stream_events_all_SHA_and_owned_files_required'
    control=reference(plan['async_control_readout']);assert control['passed'] and control['all_three_actual_updates_finite_and_identical_across_ranks']
    witness=reference(plan['async_diagnostic_witness']);assert witness['passed'] and witness['all6_current_stream_snapshots_event_reads_SHA_and_files_verified']
    assert not witness['native_SFT_work_executed'] and not witness['model_overhead_qualified']
    job=reference(witness['job']);path=str(Path(diagnostics.__file__).absolute());assert job['source_sha256'][path]==base.sha(path)
    checked=pilot.validate_plan({key:value for key,value in plan.items() if key not in METADATA})
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


cleanup_ranks=FunctionType(pilot.cleanup_ranks.__code__,{**pilot.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(pilot.main.__code__,{**pilot.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
