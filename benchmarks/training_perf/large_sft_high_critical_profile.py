"""Attribute unchanged high-only31-cache decoder costs on GPUs0/3/4.

Use nested CUDA/CPU call spans to assess the local20 balance hypothesis and
current global backward costs. Instrumented timing cannot promote performance.
"""
import argparse
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_single_bf16_high_pipeline as parent
    from . import large_sft_critical_decoder_profile as observer
except ImportError:
    import large_sft_single_bf16_high_pipeline as parent
    import large_sft_critical_decoder_profile as observer

base=parent.base
RANKS=(0,3,4)


class Stage(parent.Stage):
    wrap=observer.Stage.wrap
    wrap_frames=observer.Stage.wrap_frames
    restore_frames=observer.Stage.restore_frames
    collect_decoders=observer.Stage.collect_decoders

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.decoder_events=[];self.frame_restores=[]
        if self.torch.cuda.current_device() in RANKS:
            for layer in self.layers:
                for phase in ('forward','backward'):self.wrap(layer,phase,layer.index,'decoder')
            self.wrap_frames()

    def reset(self,*args):
        self.restore_frames()
        result=super().reset(*args)
        if self.torch.cuda.current_device() in RANKS:self.wrap_frames()
        return result


def record_profile(scope):
    parent.parent.parent.observer.record_profile(scope)
    scope['report'].setdefault('critical_decoder_profiles',[]).append(dict(
        repetition=scope['repetition'],samples=scope['execution'].collect_decoders(scope['repetition'])))


_layers=SimpleNamespace(**{**vars(parent._layers),'Stage':Stage})
_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,'layers':_layers,
    '_record_stage_profile':record_profile,'__doc__':__doc__},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')
_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,'__file__':__file__},'main')
main=parent.parent.parent.observer.parent.parent.parent.launch.normalized_main(_main,__file__)


def readout(directory):
    report=parent.readout(directory);job=base.read(directory/'job.json')
    plan=base.read(job['command'][job['command'].index('--plan')+1]);profiles=[]
    for rank in range(6):
        result=base.read(directory/f'worker/rank{rank}.result.json')
        assert len(result['critical_decoder_profiles'])==3
        _,first,last=next(row for row in plan['token_stages'] if row[0]==rank)
        for repetition,row in enumerate(result['critical_decoder_profiles']):
            assert row['repetition']==repetition;samples=row['samples']
            assert len(samples)==((last-first)*192*4 if rank in RANKS else 0)
            if rank not in RANKS:continue
            layers=[]
            for index in range(first,last):
                item=dict(layer=index,global_attention=index%6==5)
                for kind in ('decoder','attention_frame'):
                    for phase in ('forward','backward'):
                        selected=[s for s in samples if s['layer']==index and s['kind']==kind and s['phase']==phase]
                        assert len(selected)==192 and all(sum(s['document']==doc for s in selected)==32 for doc in range(6))
                        item[kind+'_'+phase+'_seconds']=sum(s['CUDA_stream_span_seconds'] for s in selected)
                layers.append(item)
            profiles.append(dict(rank=rank,repetition=repetition,warmup=repetition==0,layers=layers))
    assert len(profiles)==9
    return {**report,'schema':'large_sft_high_critical_decoder_profile_readout_v1','critical_decoder_profiles':profiles,
        'instrumented':True,'performance_promotion_allowed':False,'scope':__doc__,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
