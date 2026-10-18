"""Bounded completion observations for the prepared-only overlap model.

Require a successful >50% unobserved model pilot before GPU admission. This
worker preserves its arithmetic and two-update bound; it prepares operation
coverage for a later sustained run, without establishing that milestone.
"""
import argparse
from pathlib import Path
import sys
import time
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_marlin_resident_pipeline as parent
    from . import large_sft_native_completion_pipeline as audit
except ImportError:
    import large_sft_marlin_resident_pipeline as parent
    import large_sft_native_completion_pipeline as audit

base=parent.base


class Overlap(parent.parent.training.Overlap):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # Start before warmup/collector ingress so coverage brackets the whole
        # measured loop. Warmup operations themselves never enter the ledger.
        self.completion_observer=audit.completion.Observer(self.torch,self.torch.cuda.current_device())
        for state in self.states:
            for layer in state.layers:
                for phase in ('forward','backward'):self.observe_layer(layer,phase)

    def submit(self,phase,layer,document,start,end,before):
        self.completion_observer.submit(dict(rank=self.torch.cuda.current_device(),repetition=self.repetition,
            layer=layer,document=document,phase=phase,start=start,end=end),before)

    def observe_layer(self,layer,phase):
        original=getattr(layer,phase)
        def observed(*args):
            if self.repetition==0:return original(*args)
            assert self.repetition>0
            start=args[1] if phase=='forward' else args[0]
            incoming=args[0] if phase=='forward' else args[1]
            before=time.monotonic();result=original(*args)
            self.submit(phase,layer.index,layer.values.document,start,start+incoming.shape[1],before)
            return result
        setattr(layer,phase,observed)

    def timed(self,phase,document,start,end,operation,*args):
        if phase!='head' or self.repetition==0:return super().timed(phase,document,start,end,operation,*args)
        assert self.repetition>0
        before=time.monotonic();result=super().timed(phase,document,start,end,operation,*args)
        self.submit('head',60,document,start,end,before)
        return result

    def close(self):
        assert self.completion_observer.closed,'Completion thread must retire after the final update synchronization'
        return super().close()


_training=SimpleNamespace(**{**vars(parent.parent.training),'Overlap':Overlap})
make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,'training':_training},'make_execution')


def record_profile(scope):
    parent.record_profile(scope)
    if scope['repetition']==2:
        scope['report']['native_operation_completion']=scope['execution'].completion_observer.finish()


_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,'_make_execution':make_execution,
    '_record_stage_profile':record_profile,'__doc__':__doc__},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')


def validate_plan(plan):
    previous=parent.reference(plan['completion_control_plan']);parent.validate_plan(previous)
    changed={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
        'decision','scope','entry_script','readout_script','completion_control_plan','completion_control_readout'}
    assert set(plan)-set(previous)<=changed
    assert all(plan.get(key)==value for key,value in previous.items() if key not in changed),'Completion observations must preserve the model recipe and cost bound'
    control=parent.reference(plan['completion_control_readout'])
    assert control['passed'] and control['full_model_memory_admitted_for_this_short_run']
    assert control['measured_loop_MFU_percent']>50,'Do not GPU-screen timing overhead on an unpromising model'
    job=parent.reference(control['records']['job'])
    path=job['command'][job['command'].index('--plan')+1]
    assert path==plan['completion_control_plan']['path'] and base.sha(path)==plan['completion_control_plan']['sha256']
    paths=[p for p in plan['source_sha256'] if Path(p).name=='completion_bounds_GPU_operation_admission_v1.json']
    assert len(paths)==1
    proof=parent.reference(dict(path=paths[0],sha256=plan['source_sha256'][paths[0]]))
    assert proof['admitted'] and proof['all768_real_end_event_DtoH_CPU_bounds_and_owning_devices_passed']
    assert proof['all_observer_threads_closed']
    for name,digest in proof['source_sha256'].items():assert plan['source_sha256'][name]==digest
    for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name
    assert Path(plan['queue_directory']).name==plan['job_label']
    return {**plan,'_checkpoint_identity_verified':parent.diagnostics.verify_checkpoint(plan['checkpoint_identity'])}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


def validate_results(plan,results):
    validate=FunctionType(parent.validate_results.__code__,{**vars(parent),'validate_plan':validate_plan},'validate_results')
    report=validate(plan,results)
    coverage=audit.check_coverage(results,plan['token_stages'])
    return {**report,'native_operation_completion_coverage':coverage}


_readout=FunctionType(parent.readout.__code__,{**vars(parent),'validate_results':validate_results},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_resident_overlap_completion_pilot_v1','scope':__doc__,
        'MFU_qualified':False,'sustained600s_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
