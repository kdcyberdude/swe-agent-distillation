"""Diagnostic first-steady-update CUPTI trace of the fitted native31 model.

Trace GPUs1/3, including native Marlin shape/layer annotations and NCCL. Keep
all arithmetic and resource bounds. Profiled timings cannot promote speed.
"""
import argparse
from pathlib import Path
import sys
from types import FunctionType

try:
    from . import large_sft_marlin_resident_pipeline as parent
except ImportError:
    import large_sft_marlin_resident_pipeline as parent

base=parent.base
CARDS=(1,3)
TRACE_LIMIT=512*2**20


class Capture:
    def __init__(self,scope):
        self.torch,self.native=scope['torch'],scope['native'];self.rank=scope['rank']
        self.output=scope['output'];self.original=self.native._native_forward;self.calls=0;self.restored=False
        profiler=self.torch.profiler
        self.capture=profiler.profile(activities=[profiler.ProfilerActivity.CPU,profiler.ProfilerActivity.CUDA],
            record_shapes=False,profile_memory=False,with_stack=False)
        def observed(inputs,spec):
            n,k=spec['group_shape'];m=inputs.numel()//k
            label=f"SFT_Marlin[L={spec['layer']},M={m},N={n},K={k},stem={spec['stem']}]"
            with profiler.record_function(label):result=self.original(inputs,spec)
            self.calls+=1;return result
        self.observed=observed
        self.capture.start();self.native._native_forward=observed

    def restore(self):
        assert not self.restored and self.native._native_forward is self.observed
        self.native._native_forward=self.original;self.restored=True

    def finish(self):
        self.restore();self.capture.stop()
        path=self.output/f'rank{self.rank}.rep1.transport.cuda_trace.json'
        assert not path.exists()
        self.capture.export_chrome_trace(str(path))
        size=path.stat().st_size
        assert 0<size<=TRACE_LIMIT,'Retain oversized diagnostic trace; do not promote or repeat unchanged'
        assert self.calls>0,'Native shape annotation hook was not reached'
        return dict(rank=self.rank,repetition=1,path=str(path),sha256=base.sha(path),bytes=size,
            native_forward_annotation_calls=self.calls,native_forward_hook_restored=self.restored,
            record_shapes=False,profile_memory=False,with_stack=False,excluded_from_speed_promotion=True)


def begin(scope):
    if scope['rank'] in CARDS and scope['repetition']==1:return Capture(scope)
    return None


def record_profile(scope):
    capture=scope['_transport_profile']
    if capture is not None:
        scope['report']['transport_kernel_trace']=capture.finish()
    parent.record_profile(scope)


def retain_failure(scope):
    capture=scope.get('_transport_profile')
    if capture is not None and not capture.restored:
        if capture.native._native_forward is capture.observed:capture.restore()
        scope['report']['transport_trace_incomplete']=dict(rank=scope['rank'],repetition=scope['repetition'],
            native_forward_hook_restored=capture.restored,trace_complete=False,
            reason='Keep original bounded failure path; profiler stop could wait for failed peer work')
    parent._scope['_retain_failure_snapshot'](scope)


BEFORE='                dist.barrier();torch.cuda.synchronize();began=time.monotonic()'
AFTER='                _transport_profile=_trace_begin(locals())\n'+BEFORE


def source():
    original=parent.source();assert original.count(BEFORE)==1
    changed=original.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1)==original
    return changed


_scope={**parent._worker.__globals__,'_trace_begin':begin,'_record_stage_profile':record_profile,
    '_retain_failure_snapshot':retain_failure,'__doc__':__doc__}
exec(compile(source(),__file__+':unchanged_update_with_first_steady_CUPTI','exec'),_scope)
_worker=_scope['rank_main']
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')


def validate_plan(plan):
    previous=parent.reference(plan['transport_trace_control_plan']);parent.validate_plan(previous)
    changed={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
        'decision','scope','entry_script','readout_script','transport_trace_control_plan','transport_trace_control_readout',
        'transport_trace_physical_GPUs','transport_trace_repetition','transport_trace_max_bytes_per_GPU'}
    assert set(plan)-set(previous)<=changed
    assert all(plan.get(key)==value for key,value in previous.items() if key not in changed),'Trace must preserve the full model recipe and cost'
    assert plan['transport_trace_physical_GPUs']==list(CARDS) and plan['transport_trace_repetition']==1
    assert plan['transport_trace_max_bytes_per_GPU']==TRACE_LIMIT
    proof=parent.reference(plan['transport_trace_control_readout'])
    assert proof['passed'] and proof['full_model_memory_admitted_for_this_short_run']
    job=parent.reference(proof['records']['job']);path=job['command'][job['command'].index('--plan')+1]
    assert path==plan['transport_trace_control_plan']['path'] and base.sha(path)==plan['transport_trace_control_plan']['sha256']
    assert Path(plan['queue_directory']).name==plan['job_label']
    for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name
    return {**plan,'_checkpoint_identity_verified':parent.diagnostics.verify_checkpoint(plan['checkpoint_identity'])}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


def validate_results(plan,results):
    validate=FunctionType(parent.validate_results.__code__,{**vars(parent),'validate_plan':validate_plan},'validate_results')
    report=validate(plan,results);traces=[]
    for rank,result in enumerate(results):
        if rank not in CARDS:
            assert 'transport_kernel_trace' not in result;continue
        trace=result['transport_kernel_trace']
        assert trace['rank']==rank and trace['repetition']==1 and trace['native_forward_hook_restored']
        assert trace['native_forward_annotation_calls']>0 and trace['excluded_from_speed_promotion']
        assert trace['record_shapes'] is trace['profile_memory'] is trace['with_stack'] is False
        assert Path(trace['path']).stat().st_size==trace['bytes']<=TRACE_LIMIT
        assert base.sha(trace['path'])==trace['sha256'];traces.append(trace)
    return {**report,'transport_kernel_traces':traces,'timing_excluded_from_speed_promotion':True}


_readout=FunctionType(parent.readout.__code__,{**vars(parent),'validate_results':validate_results},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_resident_transport_kernel_profile_v1','scope':__doc__,
        'timing_qualified':False,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
