"""Exact33-cache pilot changing only measurement-observer backoff to10ms."""
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_cache33_model as parent
    from . import large_sft_completion_poll10 as polling
except ImportError:
    import large_sft_fresh_cache33_model as parent
    import large_sft_completion_poll10 as polling
base=parent.base;reference=parent.reference;GPU_MLP=parent.GPU_MLP;ADDED=parent.ADDED
SELECTED=parent.SELECTED;RESIDENT_BYTES=parent.RESIDENT_BYTES
METADATA={'poll_control_plan','poll_control_readout','completion_poll_sensitivity'}
IDENTITY={'schema','job_label','plan_path','artifact_directory','queue_directory','source_sha256','decision'}
completion=SimpleNamespace(**{**vars(parent.native_execution.__globals__['completion']),'Binding':polling.Binding})
native_execution=FunctionType(parent.native_execution.__code__,{**parent.native_execution.__globals__,'completion':completion},'make_execution')
make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,'native_execution':native_execution},'make_execution')
worker=FunctionType(parent.worker.__code__,{**parent.worker.__globals__,'_make_execution':make_execution},'rank_main')
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(parent.bound_outer.__code__,{**parent.bound_outer.__globals__,'bound_rank':bound_rank},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_outer':bound_outer},'rank_main')


def validate_poll_evidence(proof):
    assert proof['complete'] and proof['passed'] and not proof['new_GPU_work']
    assert proof['original_interval_and_all10windows_reproduced_exactly']
    assert proof['all_delayed_bounds_monotonically_reduce_or_preserve_credited_work'] and not proof['profile_overhead_causal_gain_proven']
    assert [row['additional_observation_delay_seconds'] for row in proof['sensitivity']]==[0.,.001,.005,.010,.020]
    assert all(len(row['minute_MFU_percent'])==10 for row in proof['sensitivity'])
    native=polling.parent.completion.Observer
    assert polling.Observer.observe.__code__ is native.observe.__code__
    assert polling.Observer.observe.__globals__=={**native.observe.__globals__,'time':polling.clock}
    for name in ('__init__','submit','finish','check_error'):assert getattr(polling.Observer,name) is getattr(native,name)


def validate_plan(plan):
    previous=reference(plan['poll_control_plan']);checked=parent.validate_plan(previous)
    assert set(plan)-set(previous)<=METADATA|IDENTITY
    assert all(plan.get(key)==value for key,value in previous.items() if key not in METADATA|IDENTITY),'Only completion-observer backoff may change'
    control=reference(plan['poll_control_readout'])
    assert control['passed'] and control['all18_owned_gradient_words_exact'] and control['all880_endpoint_words_exact'] and control['total_cache_sites']==33
    evidence=reference(plan['completion_poll_sensitivity']);validate_poll_evidence(evidence)
    record=evidence['source'];assert plan['source_sha256'][record['path']]==record['sha256']==base.sha(record['path'])
    # The original real-GPU query witness is still required by parent admission.
    # The very same query/timestamp body runs with only a longer sleep binding.
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__,'__doc__':__doc__},'main')
if __name__=='__main__':main()
