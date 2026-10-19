"""Fixed cache42-to41 model trial and warm-only actual global47 FP64 operands."""
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_global47_model as parent
    from . import large_sft_fresh_global47_readout as control_audit
    from . import large_sft_global41_cache as placement
    from . import large_sft_fresh_attention_capture as attention_capture
    from . import large_sft_single_bf16_high_frame as high
except ImportError:
    import large_sft_fresh_global47_model as parent
    import large_sft_fresh_global47_readout as control_audit
    import large_sft_global41_cache as placement
    import large_sft_fresh_attention_capture as attention_capture
    import large_sft_single_bf16_high_frame as high

base=parent.base
GPU_MLP=placement.swap(parent.GPU_MLP)
expected_cases=parent.expected_cases
FRAME=high._provider.__globals__['attention'].Frame
FRAME_METHODS=FRAME.forward,FRAME.backward
CAPTURE={}


@contextmanager
def weights(*args,rank,operation,**kwargs):
    with parent.weights(*args,rank=rank,operation=operation,**kwargs) as cache:
        if rank!=4:
            yield cache;return
        assert not CAPTURE
        case=attention_capture.Capture(cache.owner.torch,32212);CAPTURE['case']=case
        try:
            with case.binding(FRAME,lambda:parent.ACTIVE['report']['active_overlap_compute']):yield cache
        finally:CAPTURE.clear()


execute=FunctionType(parent.native_execution.__code__,{**parent.native_execution.__globals__,'GPU_MLP':GPU_MLP},'make_execution')


def make_execution(scope):
    parent.ACTIVE['report']=scope['report']
    return execute(scope)


def record_profile(scope):
    parent.record_profile(scope)
    if scope['rank']==4 and scope['repetition']==0:
        plan=scope['plan'];source=Path(attention_capture.__file__).resolve()
        lineage=dict(seed=7,repetition=0,document=2,layer=47,physical_gpu=4,
            source_plan_sha256=base.sha(plan['plan_path']),initial_adapter_sha256=scope['report']['initial_adapter_sha256'],
            fixture=plan['fresh_fixture'],checkpoint_identity=plan['checkpoint_identity'],
            capture_source=dict(path=str(source),sha256=base.sha(source)))
        scope['report']['fresh_global47_attention_capture']=CAPTURE['case'].export(
            parent.ACTIVE['output']/'rank4.actual_global47_attention',lineage)
    assert (FRAME.forward,FRAME.backward)==FRAME_METHODS
    scope['report'].setdefault('fresh_attention_original_frame_methods_restored_updates',[]).append(scope['repetition'])


schedule=SimpleNamespace(**{**vars(parent.schedule),'GPU_MLP':GPU_MLP})
worker=FunctionType(parent.worker.__code__,{**parent.worker.__globals__,'_make_execution':make_execution,
    '_resident':SimpleNamespace(binding=weights),'schedule':schedule,'_record_stage_profile':record_profile},'rank_main')
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker,'anchors':placement},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_rank':bound_rank},'rank_main')
_current_validate=FunctionType(parent.validate_actual.__code__,{**parent.validate_actual.__globals__,'_GPU_MLP':GPU_MLP},'validate_plan')
METADATA=parent.METADATA|{'fresh_cache47_control_plan','fresh_cache47_control_readout','fresh_global41_memory_review',
    'capture_actual_global47_attention','fresh_v4_trial_readout'}


def unchanged_recipe(plan,previous):
    assert set(plan)-set(previous)<=METADATA
    assert all(plan.get(k)==v for k,v in previous.items() if k not in METADATA),'Unapproved global41 recipe change'
    assert previous['token_GPU_MLP']==list(parent.GPU_MLP) and plan['token_GPU_MLP']==list(GPU_MLP)


def validate_plan(plan):
    previous=parent.parent.reference(plan['fresh_cache47_control_plan']);control_audit.closed_validate(previous)
    unchanged_recipe(plan,previous)
    assert plan['capture_actual_global47_attention'] is True
    proof=parent.parent.reference(plan['fresh_cache47_control_readout'])
    assert proof['passed'] and proof['all18_owned_gradient_payloads_exact'] and proof['canonical_endpoint_tensors_exact']==880
    assert proof['measured_loop_MFU_percent']<50
    trial=parent.parent.reference(plan['fresh_v4_trial_readout'])
    assert trial['passed'] and trial['measured_loop_MFU_percent']<50 and trial['weight_decoder_v4']
    memory=parent.parent.reference(plan['fresh_global41_memory_review'])
    assert memory['control_plan']==plan['fresh_cache47_control_plan'] and memory['host_pool_bytes_unchanged']
    assert memory['prospective_growth_bytes']<memory['observed_GPU4_headroom_bytes']
    assert memory['observed_host_peak_bytes']+memory['capture_host_allowance_bytes']<164*2**30
    assert not memory['actual_candidate_memory_admitted']
    return _current_validate(plan)


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


if __name__=='__main__':main()
