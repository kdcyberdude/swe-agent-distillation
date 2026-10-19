"""Bounded overlap/BF16-VJP composition with encoded-cache memory bounds."""
import argparse
import os
from pathlib import Path
import sys
from types import FunctionType

try:
    from . import large_sft_overlap_pipeline as parent
    from . import large_sft_high_BF16_VJP_pipeline as vjp
    from . import large_sft_encoded_memory_profile as memory
except ImportError:
    import large_sft_overlap_pipeline as parent
    import large_sft_high_BF16_VJP_pipeline as vjp
    import large_sft_encoded_memory_profile as memory

base=parent.base
BEFORE="            weight_cache=contexts.enter_context(prepared.binding(owner,indices,4*2**30,enabled=True))\n"
AFTER=BEFORE+"            vjp_stats=contexts.enter_context(_vjp_binding(locals()))\n            report['selective_BF16_FP32_VJP']=vjp_stats\n"


def source():
    original=parent.source();assert original.count(BEFORE)==1
    changed=original.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1)==original
    return changed


def make_execution(scope):
    execution=parent.make_execution(scope);assert memory.ACTIVE is not None
    memory.ACTIVE.attach(execution);return execution


def record_profile(scope):
    parent.record_profile(scope)
    scope['report'].setdefault('selective_VJP_dispatch_by_update',[]).append(dict(repetition=scope['repetition'],**scope['vjp_stats']))


_scope={**parent._scope,'_make_execution':make_execution,'_vjp_binding':vjp.binding,
    '_record_stage_profile':record_profile,'__doc__':__doc__}
exec(compile(source(),__file__+':original_overlap_with_VJP_and_allocator_observer','exec'),_scope)
_worker=_scope['rank_main']


def rank_main(plan,output):
    import torch
    with memory.Meter(torch).binding() as meter:
        with parent.parent.parent.parent.setup_worker.cache.binding() as proof:_worker(plan,output)
    path=output/f"rank{int(os.environ['LOCAL_RANK'])}.result.json"
    result=base.read(path);result['immutable_setup_cache']=proof
    result['encoded_allocator_memory']=meter.report();base.write(path,result)


def validate_plan(plan):
    checked=parent.validate_plan(plan)
    paths=[p for p in plan['source_sha256'] if Path(p).name==vjp.ADMISSION];assert len(paths)==1
    proof=base.read(paths[0]);assert base.sha(paths[0])==plan['source_sha256'][paths[0]]
    assert proof['admitted_for_bounded_current_model_screen'] and proof['all13_original_actual_cases_and5_shape_cases_passed']
    assert proof['original_fixed_FP64_and_zero_outlier_policy_unchanged']
    for name,digest in proof['runtime_source_sha256'].items():assert plan['source_sha256'][name]==digest
    return checked


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


def readout(directory):
    report=parent.readout(directory);job=base.read(directory/'job.json');plan=base.read(job['command'][job['command'].index('--plan')+1])
    validate_plan(plan);results=[base.read(directory/f'worker/rank{rank}.result.json') for rank in range(6)]
    dispatch=vjp.check_dispatch(plan,results);bounds=[]
    for rank,result in enumerate(results):
        proof=result['encoded_allocator_memory'];assert proof['all_wrappers_and_whole_worker_peak_API_restored']
        _,first,last=next(row for row in plan['token_stages'] if row[0]==rank)
        assert len(proof['samples'])==3*6*32*2*(last-first)
        assert proof['whole_worker_peak_allocated_bytes']==result['peak_GPU_allocated_bytes']
        assert proof['whole_worker_peak_reserved_bytes']==result['peak_GPU_reserved_bytes']
        bounds.append(dict(rank=rank,non_record_allocated_upper_bound_bytes=proof['non_record_allocated_upper_bound_bytes']))
    return {**report,'schema':'large_sft_overlap_VJP_encoded_memory_readout_v1','selective_VJP_dispatch':dispatch,
        'non_record_allocator_bounds':bounds,'scope':__doc__,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
