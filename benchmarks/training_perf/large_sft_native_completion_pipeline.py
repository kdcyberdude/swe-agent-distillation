"""Observe native operation completion in the retained high-only31-cache pilot.

Keep arithmetic, wire calls, six-document sums and optimizer unchanged. This
bounded pilot checks real-model coverage/overhead before sustained accounting.
"""
import argparse
from pathlib import Path
import sys
import time
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_single_bf16_high_pipeline as parent
    from . import large_sft_completion_bounds as completion
    from . import large_sft_overlap_interval_work as work
except ImportError:
    import large_sft_single_bf16_high_pipeline as parent
    import large_sft_completion_bounds as completion
    import large_sft_overlap_interval_work as work

base=parent.base


class Stage(parent.Stage):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.completion_observer=None
        for layer in self.layers:
            for phase in ('forward','backward'):self.observe_layer(layer,phase)

    def before_operation(self):
        if self.profile_visit//6==0:return None
        if self.completion_observer is None:
            self.completion_observer=completion.Observer(self.torch,self.torch.cuda.current_device())
        return time.monotonic()

    def after_operation(self,phase,layer,document,start,end,before):
        if before is None:return
        self.completion_observer.submit(dict(rank=self.torch.cuda.current_device(),
            repetition=self.profile_visit//6,layer=layer,document=document,phase=phase,start=start,end=end),before)

    def observe_layer(self,layer,phase):
        original=getattr(layer,phase)
        def observed(*args):
            start=args[1] if phase=='forward' else args[0]
            value=args[0] if phase=='forward' else args[1]
            before=self.before_operation();result=original(*args)
            self.after_operation(phase,layer.index,self.profile_visit%6,start,start+value.shape[1],before)
            return result
        setattr(layer,phase,observed)


def head_begin(execution):return execution.before_operation()


def head_end(execution,document,total,before):
    execution.after_operation('head',60,document,0,total,before)


def record_profile(scope):
    parent.parent.parent.observer.record_profile(scope)
    if scope['repetition']==2:
        # The original worker synchronized all CUDA work before this callback.
        scope['report']['native_operation_completion']=scope['execution'].completion_observer.finish()


SEAMS=[
    ("                    elif kind=='head':\n", "                    elif kind=='head':\n                        completion_before=_head_begin(execution)\n"),
    ('                        del states,normalized,logprobs,loss\n',
     '                        del states,normalized,logprobs,loss\n                        _head_end(execution,document,total,completion_before)\n'),
]


def source():
    original=parent.parent.parent.source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1;changed=changed.replace(before,after,1)
    restored=changed
    for before,after in reversed(SEAMS):restored=restored.replace(after,before,1)
    assert restored==original,'Only head timing observations may change worker source'
    return changed


_layers=SimpleNamespace(**{**vars(parent._layers),'Stage':Stage})
_scope={**parent._worker.__globals__,'layers':_layers,'_head_begin':head_begin,'_head_end':head_end,
    '_record_stage_profile':record_profile,'__doc__':__doc__}
exec(compile(source(),__file__+':unchanged_compute_with_completion_bounds','exec'),_scope)
_worker=_scope['rank_main']
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')


def validate_plan(plan):
    checked=parent.validate_plan(plan)
    paths=[name for name in plan['source_sha256'] if Path(name).name=='completion_bounds_GPU_operation_admission_v1.json']
    assert len(paths)==1;path=paths[0];assert base.sha(path)==plan['source_sha256'][path]
    proof=base.read(path)
    assert proof['admitted'] and proof['all768_real_end_event_DtoH_CPU_bounds_and_owning_devices_passed']
    assert proof['all_observer_threads_closed']
    for name,digest in proof['source_sha256'].items():assert plan['source_sha256'][name]==digest
    return checked


_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=parent.parent.parent.observer.parent.parent.parent.launch.normalized_main(_main,__file__)


def check_coverage(results,stages):
    owners={layer:rank for rank,first,last in stages for layer in range(first,last)}
    expected={(owners[layer],layer,doc,phase,start,min(total,start+1024))
        for layer in range(60) for doc,total in enumerate(work.TOKENS)
        for phase in ('forward','backward') for start in range(0,total,1024)}
    expected|={(owners[59],60,doc,'head',0,total) for doc,total in enumerate(work.TOKENS)}
    assert len(expected)==23046
    # Unit work values validate identities and bounds, without assigning FLOPs.
    samples=[];records=[]
    for rank,result in enumerate(results):
        proof=result['native_operation_completion']
        assert proof['rank']==rank and proof['all_events_observed_and_observer_thread_closed']
        assert proof['CPU_lower_before_enqueue_and_upper_after_CUDA_query']
        assert proof['observed_operations']==len(proof['samples'])
        assert all(row['rank']==rank for row in proof['samples'])
        samples.extend(proof['samples']);records.append(dict(rank=rank,operations=proof['observed_operations']))
    checked=work.checked_bounds(dict.fromkeys(expected,1),samples)
    assert len(checked)==46092 and {row[0] for row in checked}=={1,2}
    return dict(records=records,all46092_native_layer_head_operation_identities_and_bounds_checked=True,
        real_model_overhead_qualified=False,sustained_MFU_qualified=False)


def readout(directory):
    report=parent.readout(directory);job=base.read(directory/'job.json')
    plan=base.read(job['command'][job['command'].index('--plan')+1]);validate_plan(plan)
    proof=check_coverage([base.read(directory/f'worker/rank{rank}.result.json') for rank in range(6)],plan['token_stages'])
    return {**report,'schema':'large_sft_native_completion_pipeline_readout_v1',
        'native_operation_completion_coverage':proof,'scope':__doc__,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
