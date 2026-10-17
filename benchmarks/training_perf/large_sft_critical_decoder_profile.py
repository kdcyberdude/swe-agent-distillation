"""Attribute critical GPU4 stage spans to decoders and attention frames.

Keep the closed cached31 worker and operation objects. Nested stream spans
include waits and launch gaps; they are not kernel-only compute measurements.
"""
import argparse
import math
import os
from pathlib import Path
import sys
import time
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_cached31_service_profile as parent
except ImportError:
    import large_sft_cached31_service_profile as parent

base=parent.base


class Stage(parent.Stage):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.decoder_events=[];self.frame_restores=[]
        if self.torch.cuda.current_device()==4:
            for layer in self.layers:
                for phase in ('forward','backward'):self.wrap(layer,phase,layer.index,'decoder')
            self.wrap_frames()

    def wrap(self,owner,phase,index,kind):
        operation=getattr(owner,phase);had=phase in owner.__dict__
        def observed(*args,**kwargs):
            first=self.torch.cuda.Event(enable_timing=True);last=self.torch.cuda.Event(enable_timing=True)
            first.record();before=time.monotonic();result=operation(*args,**kwargs);after=time.monotonic();last.record()
            self.decoder_events.append(dict(repetition=self.profile_visit//6,document=self.profile_visit%6,
                layer=index,kind=kind,phase=phase,CPU_seconds=after-before,events=(first,last)))
            return result
        setattr(owner,phase,observed)
        return owner,phase,operation,observed,had

    def wrap_frames(self):
        assert not self.frame_restores
        for layer in self.layers:
            for phase in ('forward','backward'):
                self.frame_restores.append(self.wrap(layer.frame,phase,layer.index,'attention_frame'))

    def restore_frames(self):
        # Remove wrappers before replacing frames, releasing their old bound
        # methods and GPU states immediately instead of retaining reference cycles.
        for owner,phase,operation,observed,had in self.frame_restores:
            assert getattr(owner,phase) is observed
            if had:setattr(owner,phase,operation)
            else:delattr(owner,phase)
        self.frame_restores.clear()

    def reset(self,*args):
        self.restore_frames()
        result=super().reset(*args)
        if self.torch.cuda.current_device()==4:self.wrap_frames()
        return result

    def collect_decoders(self,repetition):
        rows=[]
        for record in self.decoder_events:
            assert record['repetition']==repetition
            first,last=record['events'];assert first.query() and last.query()
            seconds=first.elapsed_time(last)/1000
            assert math.isfinite(seconds) and seconds>=0
            rows.append({**{k:v for k,v in record.items() if k!='events'},'CUDA_stream_span_seconds':seconds})
        self.decoder_events.clear()
        return rows


def record_profile(namespace):
    parent.observer.record_profile(namespace)
    namespace['report'].setdefault('critical_decoder_profiles',[]).append(dict(
        repetition=namespace['repetition'],samples=namespace['execution'].collect_decoders(namespace['repetition'])))


_layers=SimpleNamespace(**{**vars(parent._layers),'Stage':Stage})
_scope={**parent._scope,'layers':_layers,'_record_stage_profile':record_profile,'__doc__':__doc__}
exec(compile(parent.source(),__file__+':unchanged_cached31_with_nested_observer','exec'),_scope)
_worker=_scope['rank_main']


def rank_main(plan,output):
    with parent.setup_worker.cache.binding() as proof:_worker(plan,output)
    path=output/f"rank{int(os.environ['LOCAL_RANK'])}.result.json"
    result=base.read(path);result['immutable_setup_cache']=proof;base.write(path,result)


def validate_plan(plan):
    checked=parent.validate_plan(plan)
    assert plan['critical_decoder_profile_rank']==4
    ref=plan['cached31_profile_acceptance'];assert base.sha(ref['path'])==ref['sha256']
    control=base.read(ref['path']);assert control['passed'] and control['peak_trainer_rss_GiB']<145
    return checked


_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=parent.observer.parent.parent.parent.launch.normalized_main(_main,__file__)


def readout(directory):
    report=parent.readout(directory);job=base.read(directory/'job.json')
    validate_plan(base.read(job['command'][job['command'].index('--plan')+1]))
    profiles=[]
    for rank in range(6):
        result=base.read(directory/f'worker/rank{rank}.result.json')
        assert len(result['critical_decoder_profiles'])==3
        for repetition,row in enumerate(result['critical_decoder_profiles']):
            assert row['repetition']==repetition
            samples=row['samples']
            if rank!=4:
                assert not samples
                continue
            assert len(samples)==7*192*4
            totals=[]
            for layer in range(41,48):
                item=dict(layer=layer,global_attention=layer%6==5)
                for kind in ('decoder','attention_frame'):
                    for phase in ('forward','backward'):
                        selected=[x for x in samples if x['layer']==layer and x['kind']==kind and x['phase']==phase]
                        assert len(selected)==192 and all(sum(x['document']==doc for x in selected)==32 for doc in range(6))
                        item[kind+'_'+phase+'_seconds']=sum(x['CUDA_stream_span_seconds'] for x in selected)
                totals.append(item)
            profiles.append(dict(rank=rank,repetition=repetition,warmup=repetition==0,layers=totals))
    return {**report,'schema':'large_sft_critical_decoder_profile_readout_v1',
        'critical_decoder_profiles':profiles,'scope':__doc__,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
