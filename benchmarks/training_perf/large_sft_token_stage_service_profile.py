"""Coarse CUDA-stream/CPU service spans for the working native-pack pilot.

Events preserve operation objects and formulas. Collect after the original
step synchronization, outside its step clock; between-update reporting stays
inside the complete-loop clock. These spans include in-call waits/launch gaps,
not just kernels. Time outside them is not automatically GPU idle time.
"""
import argparse
import math
from pathlib import Path
import sys
import time
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_qualified_native_pack_pipeline as parent
except ImportError:
    import large_sft_qualified_native_pack_pipeline as parent

base=parent.base


class Stage(parent.packed._layers.Stage):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.profile_visit=0;self.profile_events=[]

    def timed(self,phase,start,end,operation,*args):
        first=self.torch.cuda.Event(enable_timing=True);last=self.torch.cuda.Event(enable_timing=True)
        first.record();before=time.monotonic();result=operation(*args);after=time.monotonic();last.record()
        self.profile_events.append(dict(repetition=self.profile_visit//6,document=self.profile_visit%6,
            phase=phase,start=start,end=end,CPU_start_monotonic_seconds=before,
            CPU_stop_monotonic_seconds=after,events=(first,last)))
        return result

    def forward(self,hidden,start):
        return self.timed('forward',start,start+hidden.shape[1],super().forward,hidden,start)

    def backward(self,start,incoming,parameters):
        return self.timed('backward',start,start+incoming.shape[1],super().backward,start,incoming,parameters)

    def reset(self,total,position_embeddings):
        self.profile_visit+=1
        return self.timed('reset',0,total,super().reset,total,position_embeddings)

    def collect(self,repetition):
        rows=[]
        for record in self.profile_events:
            assert record['repetition']==repetition
            first,last=record['events'];assert first.query() and last.query(),'Original step synchronization did not close events'
            seconds=first.elapsed_time(last)/1000
            assert math.isfinite(seconds) and seconds>=0
            row={k:v for k,v in record.items() if k!='events'}
            assert row['CPU_stop_monotonic_seconds']>=row['CPU_start_monotonic_seconds']
            rows.append({**row,'CUDA_stream_span_seconds':seconds})
        self.profile_events.clear()
        return rows


def record_profile(namespace):
    repetition=namespace['repetition'];rows=namespace['execution'].collect(repetition)
    counts={phase:sum(row['phase']==phase for row in rows) for phase in ('forward','backward','reset')}
    assert counts==dict(forward=192,backward=192,reset=5 if repetition==0 else 6)
    namespace['report'].setdefault('stage_service_profiles',[]).append(dict(repetition=repetition,counts=counts,samples=rows))


SEAM=('                optimizer.step();_record_optimizer(locals());dist.barrier();torch.cuda.synchronize();stopped=time.monotonic()',
      '                optimizer.step();_record_optimizer(locals());dist.barrier();torch.cuda.synchronize();stopped=time.monotonic()\n'
      '                _record_stage_profile(locals())',1)


def source():
    return parent.parent.parent.original.parent.layers.stage.fast.local.attention.replace(parent.parent.source(),[SEAM])


_layers=SimpleNamespace(**{**vars(parent.packed._layers),'Stage':Stage})
_scope={**parent.rank_main.__globals__,'layers':_layers,'_record_stage_profile':record_profile,'__doc__':__doc__}
exec(compile(source(),__file__+':coarse_service_observer','exec'),_scope)
rank_main=_scope['rank_main']


def validate_plan(plan):
    checked=parent.validate_plan(plan)
    assert plan['stage_service_profile'] is True
    reference=plan['baseline_native_pack_pilot_acceptance'];assert base.sha(reference['path'])==reference['sha256']
    baseline=base.read(reference['path'])
    assert baseline['passed'] and baseline['all3_actual_updates_finite_and_identical_across_ranks']
    assert baseline['native_global_forward_dispatch_scopes_checked']==180
    return checked


_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=parent.parent.parent.launch.normalized_main(_main,__file__)


def readout(directory):
    report=parent.readout(directory);job=base.read(directory/'job.json')
    plan=base.read(job['command'][job['command'].index('--plan')+1]);validate_plan(plan)
    profiles=[]
    for rank in range(6):
        result=base.read(directory/f'worker/rank{rank}.result.json')
        assert len(result['stage_service_profiles'])==3
        for repetition,profile in enumerate(result['stage_service_profiles']):
            assert profile['repetition']==repetition
            samples=profile['samples'];expected_counts=dict(forward=192,backward=192,reset=5 if repetition==0 else 6)
            assert profile['counts']=={phase:sum(row['phase']==phase for row in samples) for phase in expected_counts}==expected_counts
            totals={phase:sum(row['CUDA_stream_span_seconds'] for row in samples if row['phase']==phase) for phase in expected_counts}
            for document,total in enumerate(plan['operation']['actual_tokens']):
                blocks=[(start,min(total,start+1024)) for start in range(0,total,1024)]
                for phase in ('forward','backward'):
                    actual=[(row['start'],row['end']) for row in samples if row['document']==document and row['phase']==phase]
                    assert actual==(blocks if phase=='forward' else blocks[::-1])
            seconds=result['rows'][repetition]['step_seconds'];service=sum(totals.values())
            assert 0<service<=seconds+.25,'CPU/GPU clock alignment or overlapping service spans need inspection'
            profiles.append(dict(rank=rank,repetition=repetition,warmup=repetition==0,step_seconds=seconds,
                CUDA_stream_span_seconds_by_phase=totals,sum_stage_stream_span_seconds=service,
                seconds_outside_stage_spans=seconds-service,
                scope='Outside spans include communication/waits, positions, head, route/norm/Adam and diagnostics; not a pure idle-time or kernel-only measurement.'))
    return {**report,'schema':'large_sft_token_stage_service_profile_readout_v1','instrumented':True,
        'stage_profiles':profiles,'scope':__doc__,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
