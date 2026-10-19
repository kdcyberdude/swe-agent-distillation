"""Current high-only31-cache pilot with operation-screened4090 VJP tiles.

Preserve the original forward and BF16 operands/FP32 accumulation. Selected
GEMM reduction order changes; historical trajectory failures stay diagnostic,
and any faster endpoint needs fresh common-native held-out qualification.
"""
import argparse
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_single_bf16_high_pipeline as parent
    from . import large_sft_bf16_vjp as vjp
except ImportError:
    import large_sft_single_bf16_high_pipeline as parent
    import large_sft_bf16_vjp as vjp

base=parent.base
ADMISSION='current_BF16_VJP_reuse_admission_v1.json'


def binding(scope):
    # The original owner Function is shared by all installed packed linears.
    # Its existing binder only needs backend.owner and a failure marker.
    weights=SimpleNamespace(backend=SimpleNamespace(owner=scope['owner']),failed=False)
    return vjp.binding(scope['policy'],weights,rank=scope['rank'],enabled=True)


BEFORE='            contexts.enter_context(execution.binding())\n'
AFTER=BEFORE+"            vjp_stats=contexts.enter_context(_vjp_binding(locals()))\n            report['selective_BF16_FP32_VJP']=vjp_stats\n"


def source():
    original=parent.parent.parent.source();assert original.count(BEFORE)==1
    changed=original.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1)==original,'Only the original owner backward binding is inserted'
    return changed


def record_profile(scope):
    parent.parent.parent.observer.record_profile(scope)
    scope['report'].setdefault('selective_VJP_dispatch_by_update',[]).append(dict(repetition=scope['repetition'],**scope['vjp_stats']))


_scope={**parent._worker.__globals__,'_vjp_binding':binding,'_record_stage_profile':record_profile,'__doc__':__doc__}
exec(compile(source(),__file__+':original_update_with_selected_VJP','exec'),_scope)
_worker=_scope['rank_main']
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')


def validate_plan(plan):
    checked=parent.validate_plan(plan)
    paths=[p for p in plan['source_sha256'] if Path(p).name==ADMISSION];assert len(paths)==1
    path=paths[0];assert base.sha(path)==plan['source_sha256'][path]
    proof=base.read(path)
    assert proof['admitted_for_bounded_current_model_screen'] and proof['all13_original_actual_cases_and5_shape_cases_passed']
    assert proof['original_fixed_FP64_and_zero_outlier_policy_unchanged'] and proof['historical_trajectory_failure_retained']
    for name,digest in proof['runtime_source_sha256'].items():assert plan['source_sha256'][name]==digest
    return checked


_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,'__file__':__file__},'main')
main=parent.parent.parent.observer.parent.parent.parent.launch.normalized_main(_main,__file__)


def check_dispatch(plan,results):
    assert len(results)==6
    rows=[]
    for rank,result in enumerate(results):
        _,first,last=next(row for row in plan['token_stages'] if row[0]==rank)
        expected=(2*(last-first)+sum(i%6==5 for i in range(first,last)))*192 if rank in (2,3,4) else 0
        assert len(result['selective_VJP_dispatch_by_update'])==3
        for repetition,row in enumerate(result['selective_VJP_dispatch_by_update']):
            assert row['repetition']==repetition and row['rank']==rank
            assert row['fast_calls']==expected*(repetition+1)
            assert row['input_dtype']=='original_BF16' and row['accumulator_dtype']=='FP32' and row['tile']==[64,128,32]
        final=result['selective_BF16_FP32_VJP'];assert final['restored'] and final['fast_calls']==expected*3
        rows.append(dict(rank=rank,selected_calls_per_update=expected,original_backward_restored=True))
    return rows


def readout(directory):
    report=parent.readout(directory);job=base.read(directory/'job.json')
    plan=base.read(job['command'][job['command'].index('--plan')+1]);validate_plan(plan)
    dispatch=check_dispatch(plan,[base.read(directory/f'worker/rank{rank}.result.json') for rank in range(6)])
    return {**report,'schema':'large_sft_high_BF16_VJP_pipeline_readout_v1','selective_VJP_dispatch':dispatch,
        'fresh_common_native_heldout_required':True,'scope':__doc__,'numerical_qualified':False,'training_quality_qualified':False,'MFU_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
