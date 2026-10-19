"""Fresh46-to47 cache-placement trial with warm-only actual GPU4 VJP inputs."""
from contextlib import contextmanager
import inspect
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_model as parent
    from . import large_sft_global47_cache as placement
except ImportError:
    import large_sft_fresh_model as parent
    import large_sft_global47_cache as placement

base=parent.base
GPU_MLP=placement.swap(parent.parent.parent.GPU_MLP)
ACTIVE={}


def expected_cases():
    return {f'model.language_model.layers.{i}.mlp.{kind}_proj' for i in range(41,48) for kind in ('gate','up')}|{
        f'model.language_model.layers.{i}.self_attn.q_proj' for i in (41,47)}


class Cache(parent.NativeCache):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.capture_open=True;self.captured={}

    def capture(self,torch,incoming,spec):
        from safetensors.torch import save_file
        row=dict(ACTIVE['report']['active_overlap_compute'])
        assert row['phase']=='B' and row['repetition']==0 and row['end']-row['start']==1024
        assert incoming.dtype==torch.bfloat16 and incoming.device.index==4
        assert bool(torch.isfinite(incoming).all()) and bool(incoming.ne(0).any())
        directory=ACTIVE['output']/'rank4.actual_VJP_inputs';directory.mkdir(exist_ok=True)
        path=directory/(spec['stem']+'.safetensors');assert not path.exists()
        save_file(dict(incoming=incoming.detach().cpu().contiguous()),str(path))
        self.captured[spec['stem']]=dict(path=str(path),sha256=base.sha(path),descriptor=spec,
            shape=list(incoming.shape),source_stride=list(incoming.stride()),actual_compute=row,
            represented_dtype='BF16',finite=True,nonzero=True,frozen_weights_exported=False)

    def matmul(self,torch,incoming,weight,spec):
        result=super().matmul(torch,incoming,weight,spec)
        if (self.stats['rank']==4 and self.capture_open and incoming.shape[0]==1024
            and parent.resident.parent.vjp.selected(spec,1024) and spec['stem'] not in self.captured):
            self.capture(torch,incoming,spec)
        return result


original=parent.native_binding.__wrapped__
native_binding=contextmanager(FunctionType(original.__code__,{**original.__globals__,'Cache':Cache},
    original.__name__,original.__defaults__,original.__closure__))


@contextmanager
def weights(*args,operation,**kwargs):
    parent.numerical_weight_operation(operation)
    with native_binding(*args,operation=operation,**kwargs) as cache:yield cache


native_execution=parent.worker.__globals__['_make_execution']
execute=FunctionType(native_execution.__code__,{**native_execution.__globals__,'GPU_MLP':GPU_MLP},'make_execution')


def make_execution(scope):
    ACTIVE['report']=scope['report']
    return execute(scope)


def record_profile(scope):
    parent.worker.__globals__['_record_stage_profile'](scope)
    cache=scope['weight_cache']
    if scope['repetition']==0:
        if scope['rank']==4:assert set(cache.captured)==expected_cases()
        else:assert not cache.captured
        cache.capture_open=False
        scope['report']['actual_GPU4_VJP_inputs']=dict(cases=list(cache.captured.values()),
            reset_warmup_only=True,measured_update_capture=False,frozen_weights_exported=False)
    else:assert not cache.capture_open


schedule=SimpleNamespace(**{**vars(parent.worker.__globals__['schedule']),'GPU_MLP':GPU_MLP})
worker=FunctionType(parent.worker.__code__,{**parent.worker.__globals__,'_make_execution':make_execution,
    '_resident':SimpleNamespace(binding=weights),'schedule':schedule,'_record_stage_profile':record_profile},'rank_main')
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker,'anchors':placement},'rank_main')
bound_rank=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'owned_rank':owned_rank},'rank_main')


def rank_main(plan,output):
    assert not ACTIVE;ACTIVE['output']=output
    try:return bound_rank(plan,output)
    finally:ACTIVE.clear()


def validator_source():
    original=inspect.getsource(parent.validate_plan)
    before="plan['token_GPU_MLP']==list(parent.parent.GPU_MLP)";after="plan['token_GPU_MLP']==list(_GPU_MLP)"
    assert original.count(before)==1
    changed=original.replace(before,after,1);assert changed.replace(after,before,1)==original
    return changed


namespace={**parent.validate_plan.__globals__,'_GPU_MLP':GPU_MLP}
exec(compile(validator_source(),__file__+':same_plan_actual_cache_selection','exec'),namespace)
validate_actual=namespace['validate_plan']
METADATA={'schema','job_label','plan_path','queue_directory','artifact_directory','source_sha256','decision',
    'token_GPU_MLP','fresh_control_plan','fresh_control_readout','capture_actual_GPU4_VJP_incomings','cache_swap_memory_review'}


def unchanged_recipe(plan,previous):
    assert set(plan)-set(previous)<=METADATA
    assert all(plan.get(k)==v for k,v in previous.items() if k not in METADATA),'Unapproved recipe change'
    assert previous['token_GPU_MLP']==list(parent.parent.parent.GPU_MLP) and plan['token_GPU_MLP']==list(GPU_MLP)


def validate_plan(plan):
    previous=parent.reference(plan['fresh_control_plan']);parent.validate_plan(previous)
    unchanged_recipe(plan,previous)
    assert plan['capture_actual_GPU4_VJP_incomings'] is True
    proof=parent.reference(plan['fresh_control_readout'])
    assert proof['passed'] and proof['full_model_memory_admitted_for_this_short_run']
    memory=parent.reference(plan['cache_swap_memory_review'])
    assert memory['host_pool_bytes_unchanged'] and memory['prospective_growth_bytes']<memory['observed_GPU4_headroom_bytes']
    assert memory['control_plan']==plan['fresh_control_plan'] and not memory['actual_candidate_memory_admitted']
    return validate_actual(plan)


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


if __name__=='__main__':main()
