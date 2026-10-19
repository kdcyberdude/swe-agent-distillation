"""Trace GPU3 communication/compute and measure actual boundary-layer service.

Add CUDA/CPU event spans around unchanged bound methods. Preserve the full
overlap worker, storage, objective and updates. Capture one measured update on
GPU3 with CUPTI; trace/export overhead precludes performance promotion.
"""
import argparse
from pathlib import Path
import sys
from types import FunctionType

try:
    from . import large_sft_overlap_pipeline as parent
except ImportError:
    import large_sft_overlap_pipeline as parent

base=parent.base


def instrument(execution):
    def wrap(layer,phase):
        original=getattr(layer,phase)
        def call(*args):
            start=args[1] if phase=='forward' else args[0]
            value=args[0] if phase=='forward' else args[1]
            return execution.timed('boundary20_'+phase,layer.values.document,start,start+value.shape[1],original,*args)
        return call
    count=0
    for state in execution.states:
        for layer in state.layers:
            if layer.index!=20:continue
            layer.forward=wrap(layer,'forward');layer.backward=wrap(layer,'backward');count+=1
    assert count==(len(execution.states) if execution.stage==2 else 0)
    return execution


def traced(execution,execute,scope):
    if scope['rank']!=3 or scope['repetition']!=1:return execute(scope)
    torch=execution.torch
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,profile_memory=False,with_stack=False) as capture:
        result=execute(scope)
    path=scope['output']/'rank3.repetition1.cuda_trace.json';capture.export_chrome_trace(str(path))
    size=path.stat().st_size;assert 0<size<=4*2**30,'GPU3 trace exceeds declared4GiB output bound'
    scope['report']['critical_trace']=dict(path=str(path),sha256=base.sha(path),bytes=size,rank=3,repetition=1,
        activities=['CPU','CUDA'],record_shapes=False,profile_memory=False,with_stack=False,
        trace_and_export_inside_step_clock=True,performance_promotion_allowed=False)
    return result


def make_execution(scope):
    execution=instrument(parent.make_execution(scope));execute=execution.execute
    execution.execute=lambda current:traced(execution,execute,current)
    return execution


_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,'_make_execution':make_execution},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')
_cleanup=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'__file__':__file__,
    'rank_main':rank_main,'cleanup_ranks':_cleanup},'main')


def readout(directory):
    report=parent.readout(directory);profiles=[]
    for rank in range(6):
        result=base.read(directory/f'worker/rank{rank}.result.json')
        if rank==3:
            trace=result['critical_trace'];assert trace['rank']==3 and trace['repetition']==1
            assert base.sha(trace['path'])==trace['sha256'] and Path(trace['path']).stat().st_size==trace['bytes']<=4*2**30
            assert trace['trace_and_export_inside_step_clock'] and not trace['performance_promotion_allowed']
        else:assert 'critical_trace' not in result
        for repetition,profile in enumerate(result['stage_service_profiles']):
            rows=[row for row in profile['samples'] if row['phase'].startswith('boundary20_')]
            assert len(rows)==(384 if rank==3 else 0)
            if rank!=3:continue
            for phase in ('forward','backward'):
                selected=[row for row in rows if row['phase']=='boundary20_'+phase]
                assert [(row['document'],row['start'],row['end']) for row in selected]==[
                    (document,start,min(total,start+1024)) for document,total in enumerate(parent.training.mixed.memory.TOTALS)
                    for start in (range(0,total,1024) if phase=='forward' else reversed(range(0,total,1024)))]
            profiles.append(dict(rank=rank,repetition=repetition,warmup=repetition==0,
                CUDA_stream_span_seconds={phase:sum(row['CUDA_stream_span_seconds'] for row in rows if row['phase']=='boundary20_'+phase)
                    for phase in ('forward','backward')}))
    assert len(profiles)==3
    return {**report,'schema':'large_sft_overlap_boundary20_profile_readout_v1','boundary20_profiles':profiles,
        'critical_trace':base.read(directory/'worker/rank3.result.json')['critical_trace'],
        'instrumented':True,'performance_promotion_allowed':False,'scope':__doc__,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
