"""Short unchanged SFT pilot with conservative current-stream packet bounds.

Require a closed above50 asynchronous-diagnostic pilot before GPU admission.
Every original diagnostic stays enabled. This screen establishes observer
coverage and cost, not sustained MFU, hardware counters or longer quality.
"""
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_async_diagnostic_model as parent
    from . import large_sft_current_packet_completion as completion
except ImportError:
    import large_sft_fresh_async_diagnostic_model as parent
    import large_sft_current_packet_completion as completion

base=parent.base
native_execution=parent.worker.__globals__['_make_execution']


def make_execution(scope):
    execution=native_execution(scope)
    observer=completion.Binding(execution,scope['plan']['token_stages'])
    native_close=execution.close
    def close():
        result=native_close()
        scope['report']['packet_completion']=observer.finish()
        return result
    execution.close=close
    return execution


worker=FunctionType(parent.worker.__code__,{**parent.worker.__globals__,'_make_execution':make_execution},'rank_main')
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(parent.bound_outer.__code__,{**parent.bound_outer.__globals__,'bound_rank':bound_rank},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_outer':bound_outer},'rank_main')
METADATA={'completion_control_plan','completion_control_readout','fresh_completion_witness'}


def validate_plan(plan):
    reference=parent.pilot.parent.parent.parent.reference
    previous=reference(plan['completion_control_plan']);parent.validate_plan(previous)
    allowed=parent.IDENTITY|METADATA
    assert set(plan)-set(previous)<=allowed
    assert all(plan.get(key)==value for key,value in previous.items() if key not in allowed),'Completion must preserve all training arithmetic, diagnostics and bounds'
    control=reference(plan['completion_control_readout'])
    assert control['passed'] and control['all_original_per_update_finite_Adam_SHA_change_replica_and_gradient_file_checks_retained']
    assert control['measured_loop_MFU_percent']>50,'Do not admit observer overhead on a below50 pilot'
    witness=reference(plan['fresh_completion_witness'])
    assert witness['passed'] and witness['all768_real_end_event_DtoH_CPU_bounds_and_owning_devices_passed']
    path=str(Path(completion.completion.__file__).absolute())
    assert witness['source_sha256'][path]==plan['source_sha256'][path]==base.sha(path),'Completion observer must match the actual GPU witness'
    checked=parent.validate_plan({key:value for key,value in plan.items() if key not in METADATA})
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
