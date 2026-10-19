"""Measure setup caching with the closed31-cache/ring memory geometry.

Keep original model math, limits and allocator witnesses. Add the existing
coarse event observer and immutable setup cache. This is a bounded composition
screen, not shared storage, document overlap or quality qualification.
"""
import argparse
import os
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_expandable31_KV_pipeline as parent
    from . import large_sft_token_stage_service_profile as observer
    from . import large_sft_cached_setup_pipeline as setup_worker
    from . import large_sft_cached_setup_readout as setup_audit
except ImportError:
    import large_sft_expandable31_KV_pipeline as parent
    import large_sft_token_stage_service_profile as observer
    import large_sft_cached_setup_pipeline as setup_worker
    import large_sft_cached_setup_readout as setup_audit

base=parent.base


class Stage(parent.parent.Stage):
    timed=observer.Stage.timed
    collect=observer.Stage.collect

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.profile_visit=0;self.profile_events=[]

    def forward(self,hidden,start):
        return self.timed('forward',start,start+hidden.shape[1],super().forward,hidden,start)

    def backward(self,start,incoming,parameters):
        return self.timed('backward',start,start+incoming.shape[1],super().backward,start,incoming,parameters)

    def reset(self,total,position_embeddings):
        self.profile_visit+=1
        return self.timed('reset',0,total,super().reset,total,position_embeddings)


def source():
    original=parent.source();before,after,count=observer.SEAM
    assert count==original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


_layers=SimpleNamespace(**{**vars(parent.rank_main.__globals__['layers']),'Stage':Stage})
_scope={**parent.rank_main.__globals__,'layers':_layers,'_record_stage_profile':observer.record_profile,'__doc__':__doc__}
exec(compile(source(),__file__+':unchanged31_with_service_events','exec'),_scope)
_worker=_scope['rank_main']


def rank_main(plan,output):
    with setup_worker.cache.binding() as proof:_worker(plan,output)
    path=output/f"rank{int(os.environ['LOCAL_RANK'])}.result.json"
    result=base.read(path);result['immutable_setup_cache']=proof;base.write(path,result)


_validate_cache=FunctionType(setup_worker.validate_plan.__code__,{**vars(setup_worker),'parent':parent},'validate_plan')


def validate_plan(plan):
    checked=_validate_cache(plan)
    assert plan['stage_service_profile'] is True
    ref=plan['baseline31_pilot_acceptance'];assert base.sha(ref['path'])==ref['sha256']
    baseline=base.read(ref['path'])
    assert baseline['passed'] and baseline['lossless_device_MLP_cache_scopes_checked']==558
    assert baseline['native_local_KV_lookahead_scopes_checked']==900
    assert baseline['native_global_forward_dispatch_scopes_checked']==180
    return checked


_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=observer.parent.parent.parent.launch.normalized_main(_main,__file__)
_profile_readout=FunctionType(observer.readout.__code__,{**vars(observer),'parent':parent,
    'validate_plan':validate_plan},'readout')
_cache_readout=FunctionType(setup_audit._readout.__code__,{**setup_audit._readout.__globals__,
    'parent':SimpleNamespace(readout=_profile_readout),'validate_plan':validate_plan},'readout')


def readout(directory):
    return {**_cache_readout(directory),'schema':'large_sft_cached31_service_profile_readout_v1','scope':__doc__}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
