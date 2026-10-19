"""Measure critical-stage raw-host record waits without changing computation.

CUDA events bracket the original Cache.take call for full host MLP records
and previous_root on GPU3/4. Spans include waits and CPU metadata enqueue gaps;
it is not a DMA bandwidth or pure-idle measurement. No new performance claim.
"""
from contextlib import contextmanager
import argparse
from pathlib import Path
import sys
import time
from types import FunctionType,SimpleNamespace
import weakref

try:
    from . import large_sft_single_bf16_high_pipeline as parent
    from . import large_sft_token_values as values
    from . import large_sft_local_KV_lookahead as lookahead
except ImportError:
    import large_sft_single_bf16_high_pipeline as parent
    import large_sft_token_values as values
    import large_sft_local_KV_lookahead as lookahead

base=parent.base


class Stage(parent.Stage):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.host_wait_events=[]
        for layer in self.layers:
            layer.values.host_wait_owner=weakref.ref(self)
            layer.values.host_wait_layer=layer.index

    def collect_host_waits(self,repetition):
        result=[]
        for row in self.host_wait_events:
            assert row['repetition']==repetition
            before,after=row['events'];assert before.query() and after.query()
            result.append({**{key:value for key,value in row.items() if key!='events'},
                'CUDA_wait_scope_seconds':before.elapsed_time(after)/1000})
        self.host_wait_events.clear();return result


def measured(original,receiver,cache,start,kind):
    owner=cache.host_wait_owner();assert owner is not None
    before=cache.torch.cuda.Event(enable_timing=True);after=cache.torch.cuda.Event(enable_timing=True)
    before.record();began=time.monotonic();result=original(receiver,start);stopped=time.monotonic();after.record()
    owner.host_wait_events.append(dict(repetition=owner.profile_visit//6,document=owner.profile_visit%6,
        layer=cache.host_wait_layer,start=start,end=min(start+1024,cache.total),kind=kind,
        CPU_profiled_call_seconds=stopped-began,events=(before,after)))
    return result


def profiled_take(original,cache,start):
    if cache.device.index not in (3,4) or cache.host_width!=59136:return original(cache,start)
    return measured(original,cache,cache,start,'record_take')


def profiled_root(original,layer,start):
    if layer.values.device.index not in (3,4):return original(layer,start)
    return measured(original,layer,layer.values,start,'lookahead_root')


@contextmanager
def take_events():
    original=values.Cache.take;original_root=lookahead.Layer.previous_root
    def call(cache,start):return profiled_take(original,cache,start)
    def root(layer,start):return profiled_root(original_root,layer,start)
    values.Cache.take=call;lookahead.Layer.previous_root=root
    try:yield
    finally:
        assert values.Cache.take is call and lookahead.Layer.previous_root is root
        values.Cache.take=original;lookahead.Layer.previous_root=original_root


def record(namespace):
    parent._worker.__globals__['_record_stage_profile'](namespace)
    rows=namespace['execution'].collect_host_waits(namespace['repetition'])
    namespace['report'].setdefault('critical_host_wait_profiles',[]).append(dict(
        repetition=namespace['repetition'],samples=rows))


_layers=SimpleNamespace(**{**vars(parent._layers),'Stage':Stage})
_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,'layers':_layers,
    '_record_stage_profile':record},'rank_main')
_rank=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')


def rank_main(plan,output):
    with take_events():_rank(plan,output)


def validate_plan(plan):
    checked=parent.validate_plan(plan)
    assert plan['critical_host_wait_profile_GPUs']==[3,4]
    record=plan['high_only_PDS_pilot_acceptance'];assert base.sha(record['path'])==record['sha256']
    baseline=base.read(record['path']);assert baseline['passed'] and baseline['actual_high_only_PDS_backend_scopes_checked']==180
    return checked


_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=parent.parent.parent.observer.parent.parent.parent.launch.normalized_main(_main,__file__)


def readout(directory):
    job=base.read(directory/'job.json');plan=base.read(job['command'][job['command'].index('--plan')+1])
    validate_plan(plan);report=parent.readout(directory);profiles=[]
    for rank in range(6):
        result=base.read(directory/f'worker/rank{rank}.result.json')
        assert len(result['critical_host_wait_profiles'])==3
        host=[layer['index'] for layer in result['rows'][0]['documents'][0]['execution']['layers']
            if not layer['value_cache']['lossless_GPU_MLP']]
        local=[layer['index'] for layer in result['rows'][0]['documents'][0]['execution']['layers'] if layer['index']%6!=5]
        for repetition,profile in enumerate(result['critical_host_wait_profiles']):
            rows=profile['samples'];assert profile['repetition']==repetition
            assert len(rows)==(len(host)*192+len(local)*186 if rank in (3,4) else 0)
            if rank in (3,4):
                for document,total in enumerate(plan['operation']['actual_tokens']):
                    blocks=[(start,min(total,start+1024)) for start in reversed(range(0,total,1024))]
                    for layer in host:
                        actual=[(row['start'],row['end']) for row in rows if row['kind']=='record_take' and row['document']==document and row['layer']==layer]
                        assert actual==blocks
                    root_blocks=[(start,start+1024) for start in reversed(range(0,((total-1)//1024)*1024,1024))]
                    for layer in local:
                        actual=[(row['start'],row['end']) for row in rows if row['kind']=='lookahead_root' and row['document']==document and row['layer']==layer]
                        assert actual==root_blocks
            profiles.append(dict(rank=rank,repetition=repetition,records=len(rows),
                CUDA_wait_scope_seconds=sum(row['CUDA_wait_scope_seconds'] for row in rows),
                CPU_profiled_call_seconds=sum(row['CPU_profiled_call_seconds'] for row in rows),
                CUDA_seconds_by_kind={kind:sum(row['CUDA_wait_scope_seconds'] for row in rows if row['kind']==kind)
                    for kind in ('record_take','lookahead_root')}))
    return {**report,'schema':'large_sft_critical_host_wait_profile_readout_v1','profiles':profiles,
        'scope':__doc__,'instrumented':True,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
