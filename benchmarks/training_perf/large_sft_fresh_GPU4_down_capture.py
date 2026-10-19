"""Warm-only down-projection inputs from the unchanged two-card SFT recipe.

Capture seven actual frozen input-gradient matrices on GPU4. Keep the original
matrix result, updates, all validation, and both selected VJP domains unchanged.
This diagnostic does not promote performance or training quality.
"""
from contextlib import contextmanager
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_GPU24_VJP_model as pilot
except ImportError:
    import large_sft_fresh_GPU24_VJP_model as pilot

base=pilot.base
ACTIVE={}
STEMS={f'model.language_model.layers.{index}.mlp.down_proj' for index in range(41,48)}


class Cache(pilot.Cache):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.capture_open=True;self.captured={}

    def matmul(self,torch,incoming,weight,spec):
        result=super().matmul(torch,incoming,weight,spec)
        if self.stats['rank']==4 and self.capture_open and incoming.shape[0]==1024 and spec['stem'] in STEMS and spec['stem'] not in self.captured:
            from safetensors.torch import save_file
            row=dict(ACTIVE['report']['active_overlap_compute'])
            assert row['phase']=='B' and row['repetition']==0 and row['document']==0
            assert row['start']==30720 and row['end']==31744
            assert incoming.dtype==torch.bfloat16 and incoming.device.index==4 and list(incoming.shape)==[1024,5376]
            assert list(incoming.stride())==[5376,1] and list(weight.shape)==list(spec['shape'])==[5376,21504], dict(
                incoming_stride=list(incoming.stride()),weight_shape=list(weight.shape),descriptor_shape=list(spec['shape']))
            assert bool(torch.isfinite(incoming).all()) and bool(incoming.ne(0).any())
            directory=ACTIVE['output']/'rank4.actual_down_VJP_inputs';directory.mkdir(exist_ok=True)
            path=directory/(spec['stem']+'.safetensors');assert not path.exists()
            save_file(dict(incoming=incoming.detach().cpu().contiguous()),str(path))
            self.captured[spec['stem']]=dict(path=str(path),sha256=base.sha(path),descriptor=spec,
                shape=list(incoming.shape),source_stride=list(incoming.stride()),actual_compute=row,
                represented_dtype='BF16',finite=True,nonzero=True,frozen_weights_exported=False)
        return result


original=pilot.native_binding.__wrapped__
native_binding=contextmanager(FunctionType(original.__code__,{**original.__globals__,'Cache':Cache},
    original.__name__,original.__defaults__,original.__closure__))
original_weights=pilot.weights.__wrapped__
weights=contextmanager(FunctionType(original_weights.__code__,{**original_weights.__globals__,'native_binding':native_binding},
    original_weights.__name__,original_weights.__defaults__,original_weights.__closure__))


def make_execution(scope):
    ACTIVE['report']=scope['report']
    return pilot.worker.__globals__['_make_execution'](scope)


def record_profile(scope):
    pilot.worker.__globals__['_record_stage_profile'](scope)
    cache=scope['weight_cache']
    if scope['repetition']==0:
        assert set(cache.captured)==(STEMS if scope['rank']==4 else set())
        cache.capture_open=False
        scope['report']['actual_GPU4_down_VJP_inputs']=dict(cases=list(cache.captured.values()),
            reset_warmup_only=True,measured_update_capture=False,frozen_weights_exported=False)
    else:assert not cache.capture_open


worker=FunctionType(pilot.worker.__code__,{**pilot.worker.__globals__,'_resident':SimpleNamespace(binding=weights),
    '_make_execution':make_execution,'_record_stage_profile':record_profile},'rank_main')
owned_rank=FunctionType(pilot.owned_rank.__code__,{**pilot.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(pilot.bound_rank.__code__,{**pilot.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')


def rank_main(plan,output):
    assert not ACTIVE;ACTIVE['output']=output
    try:return bound_rank(plan,output)
    finally:ACTIVE.clear()


METADATA={'GPU24_VJP_control_plan','GPU24_VJP_control_readout','capture_actual_GPU4_down_VJP_incomings'}


def validate_plan(plan):
    previous=pilot.parent.parent.parent.reference(plan['GPU24_VJP_control_plan']);pilot.validate_plan(previous)
    allowed={'schema','job_label','plan_path','queue_directory','artifact_directory','source_sha256','decision'}|METADATA
    assert set(plan)-set(previous)<=allowed
    assert all(plan.get(k)==v for k,v in previous.items() if k not in allowed),'Capture must preserve the complete closed recipe and bounds'
    assert plan['capture_actual_GPU4_down_VJP_incomings'] is True
    control=pilot.parent.parent.parent.reference(plan['GPU24_VJP_control_readout'])
    assert control['passed'] and control['all_three_actual_updates_finite_and_identical_across_ranks']
    checked=pilot.validate_plan({k:v for k,v in plan.items() if k not in METADATA})
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


cleanup_ranks=FunctionType(pilot.cleanup_ranks.__code__,{**pilot.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(pilot.main.__code__,{**pilot.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


if __name__=='__main__':main()
