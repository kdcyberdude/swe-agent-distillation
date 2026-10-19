"""Passive all-rank relay waits and warm-only actual GPU2 frozen-VJP inputs.

Keep the closed GPU4-VJP pilot's arithmetic, placement, bounds and update checks.
This diagnostic run cannot promote throughput or qualify training quality.
"""
from contextlib import contextmanager
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_GPU4_VJP_model as pilot
    from . import large_sft_host_relay_wait_profile as waits
except ImportError:
    import large_sft_fresh_GPU4_VJP_model as pilot
    import large_sft_host_relay_wait_profile as waits

base=pilot.base
relay=pilot.parent.parent.parent
ACTIVE={}
STEMS={f'model.language_model.layers.{index}.mlp.{kind}_proj' for index in range(9) for kind in ('gate','up')}|{
    'model.language_model.layers.5.self_attn.q_proj'}


class Cache(pilot.Cache):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.capture_open=True;self.captured={}

    def matmul(self,torch,incoming,weight,spec):
        result=super().matmul(torch,incoming,weight,spec)
        if self.stats['rank']==2 and self.capture_open and incoming.shape[0]==1024 and spec['stem'] in STEMS and spec['stem'] not in self.captured:
            from safetensors.torch import save_file
            row=dict(ACTIVE['report']['active_overlap_compute'])
            assert row['phase']=='B' and row['repetition']==0 and row['end']-row['start']==1024
            assert incoming.dtype==torch.bfloat16 and incoming.device.index==2
            assert bool(torch.isfinite(incoming).all()) and bool(incoming.ne(0).any())
            directory=ACTIVE['output']/'rank2.actual_VJP_inputs';directory.mkdir(exist_ok=True)
            path=directory/(spec['stem']+'.safetensors');assert not path.exists()
            save_file(dict(incoming=incoming.detach().cpu().contiguous()),str(path))
            self.captured[spec['stem']]=dict(path=str(path),sha256=base.sha(path),descriptor=spec,
                shape=list(incoming.shape),source_stride=list(incoming.stride()),actual_compute=row,
                represented_dtype='BF16',finite=True,nonzero=True,frozen_weights_exported=False)
        return result


original=pilot.native_binding.__wrapped__
native_binding=contextmanager(FunctionType(original.__code__,{**original.__globals__,'Cache':Cache},
    original.__name__,original.__defaults__,original.__closure__))


@contextmanager
def weights(*args,operation,**kwargs):
    pilot.parent.parent.numerical_weight_operation(operation)
    with native_binding(*args,operation=operation,**kwargs) as cache:yield cache


class Overlap(relay.Overlap):
    __init__=FunctionType(relay.Overlap.__init__.__code__,{**relay.Overlap.__init__.__globals__,
        'wire':SimpleNamespace(Runtime=waits.Runtime)},'__init__')


native_execution=pilot.parent.execute
execute=FunctionType(native_execution.__code__,{**native_execution.__globals__,
    'training':SimpleNamespace(**{**vars(native_execution.__globals__['training']),'Overlap':Overlap})},'make_execution')


def make_execution(scope):
    ACTIVE['report']=scope['report'];execution=execute(scope)
    scope['report']['host_relay_request_waits']=execution.runtime.wait_samples
    return execution


def record_profile(scope):
    pilot.worker.__globals__['_record_stage_profile'](scope)
    cache=scope['weight_cache']
    if scope['repetition']==0:
        assert set(cache.captured)==(STEMS if scope['rank']==2 else set())
        cache.capture_open=False
        scope['report']['actual_GPU2_VJP_inputs']=dict(cases=list(cache.captured.values()),
            reset_warmup_only=True,measured_update_capture=False,frozen_weights_exported=False)
    else:assert not cache.capture_open


worker=FunctionType(pilot.worker.__code__,{**pilot.worker.__globals__,
    '_resident':SimpleNamespace(binding=weights),'_make_execution':make_execution,
    '_record_stage_profile':record_profile},'rank_main')
owned_rank=FunctionType(pilot.owned_rank.__code__,{**pilot.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(pilot.bound_rank.__code__,{**pilot.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')


def rank_main(plan,output):
    assert not ACTIVE;ACTIVE['output']=output
    try:return bound_rank(plan,output)
    finally:ACTIVE.clear()


METADATA={'GPU4_VJP_control_plan','GPU4_VJP_control_readout','capture_actual_GPU2_VJP_incomings','all_rank_CPU_request_wait_observation'}


def validate_plan(plan):
    previous=pilot.parent.parent.reference(plan['GPU4_VJP_control_plan']);pilot.validate_plan(previous)
    allowed=pilot.METADATA|METADATA
    assert set(plan)-set(previous)<=allowed
    assert all(plan.get(k)==v for k,v in previous.items() if k not in allowed),'Diagnostic must preserve the closed recipe and bounds'
    assert plan['capture_actual_GPU2_VJP_incomings'] is True and plan['all_rank_CPU_request_wait_observation'] is True
    control=pilot.parent.parent.reference(plan['GPU4_VJP_control_readout'])
    assert control['passed'] and control['timing_instrumented'] and not control['MFU_qualified']
    checked=pilot.validate_plan({k:v for k,v in plan.items() if k not in METADATA})
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


cleanup_ranks=FunctionType(pilot.cleanup_ranks.__code__,{**pilot.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(pilot.main.__code__,{**pilot.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


if __name__=='__main__':main()
