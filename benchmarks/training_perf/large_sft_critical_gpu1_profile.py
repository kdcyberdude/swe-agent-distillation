"""Diagnostic native31 GPU1 trace; original164GiB trainer/caps,3GiB artifact cap.

Keep all training arithmetic and the tested shared-apply collector. Record CUDA
for one steady update and CPU labels only in eight original backward packets.
Profiled times do not promote MFU; untagged kernels have no matrix-shape claim.
"""
import argparse
from contextlib import contextmanager
import inspect
from pathlib import Path
import sys
from types import FunctionType

try:
    from . import large_sft_windowed_transport_profile as window
except ImportError:
    import large_sft_windowed_transport_profile as window

resident=window.parent
base=window.base
CARDS=(1,)
TRACE_LIMIT=3*2**30


def begin_source():
    original=inspect.getsource(window.begin);before="scope['rank']==3";after="scope['rank']==1"
    assert original.count(before)==1
    return original.replace(before,after,1)


scope=dict(window.begin.__globals__)
exec(compile(begin_source(),__file__+':same_capture_target_GPU1','exec'),scope)
begin=scope['begin']


@contextmanager
def artifact_budget():
    previous=resident.TRACE_LIMIT;resident.TRACE_LIMIT=TRACE_LIMIT
    try:yield
    finally:resident.TRACE_LIMIT=previous


def validate_capture_proof(record):
    proof=window.parent.parent.reference(record)
    assert proof['physical_gpu']==1,'Collector proof must cover actualGPU1'
    return window.validate_capture_proof(record)


def plan_source():
    original=inspect.getsource(window.validate_plan)
    before="plan['transport_trace_physical_GPUs']==[3]";after="plan['transport_trace_physical_GPUs']==[1]"
    assert original.count(before)==1
    return original.replace(before,after,1)


plan_scope={**window.validate_plan.__globals__,'validate_capture_proof':validate_capture_proof}
exec(compile(plan_source(),__file__+':same_model_plan_GPU1_trace','exec'),plan_scope)
_validate=plan_scope['validate_plan']


def validate_plan(plan):
    assert Path(plan['artifact_directory']).name==plan['job_label'],'Per-run trace directory required'
    with artifact_budget():return _validate(plan)


_worker=FunctionType(window._worker.__code__,{**window._worker.__globals__,'_trace_begin':begin,'__doc__':__doc__},'rank_main')
rank_main=FunctionType(window.rank_main.__code__,{**window.rank_main.__globals__,'_worker':_worker},'rank_main')
cleanup_ranks=FunctionType(window.cleanup_ranks.__code__,{**window.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
_main=FunctionType(window.main.__code__,{**window.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


def main():
    with artifact_budget():return _main()


_validate_results=FunctionType(resident.validate_results.__code__,{**vars(resident),'validate_plan':validate_plan,'CARDS':CARDS,'TRACE_LIMIT':TRACE_LIMIT},'validate_results')


def validate_results(plan,results):
    report=_validate_results(plan,results);trace=results[1]['transport_kernel_trace']
    assert trace['bounded_CPU_annotations'] and trace['CUDA_continuous_for_entire_capture']
    assert trace['CPU_annotation_windows']==8 and trace['native_calls_outside_CPU_windows']>0
    assert trace['actual_apply_hook_restored'] and trace['native_forward_unmodified']
    assert trace['prepared_projection_groups']==48
    return {**report,'CPU_annotation_document':window.DOCUMENT,'CPU_backward_packet_starts':list(window.STARTS),
        'shape_qualification_scope':'Only actual native calls inside eight CPU-annotated backward packets have matrix/layer labels. Other CUDA kernels remain activity/geometry evidence, not full-update matrix identities.'}


_readout=FunctionType(resident._readout.__code__,{**resident._readout.__globals__,'validate_results':validate_results},'readout')


def readout(directory):
    with artifact_budget():report=_readout(directory)
    return {**report,'schema':'large_sft_critical_GPU1_windowed_transport_profile_v1','scope':__doc__,
        'transport_trace_artifact_budget_bytes':TRACE_LIMIT,'timing_excluded_from_speed_promotion':True,
        'timing_qualified':False,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
