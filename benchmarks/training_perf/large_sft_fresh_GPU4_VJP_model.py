"""Short training screen for the actual-input-qualified GPU4 BF16/FP32 VJP tile."""
from contextlib import contextmanager
import inspect
from pathlib import Path
import time
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_global47_model as parent
    from . import large_sft_fresh_global47_readout as control_audit
    from . import large_sft_bf16_linear as mm
    from . import large_sft_fresh_VJP_probe as operation
except ImportError:
    import large_sft_fresh_global47_model as parent
    import large_sft_fresh_global47_readout as control_audit
    import large_sft_bf16_linear as mm
    import large_sft_fresh_VJP_probe as operation

base=parent.base
GPU_MLP=parent.GPU_MLP
schedule=parent.schedule
TILE=(64,128,32)
ROWS={1024,*operation.TAILS}
STEMS=operation.expected_stems()


def qualified(rank,incoming,weight,spec,torch):
    return (rank==4 and spec['stem'] in STEMS and incoming.ndim==weight.ndim==2
        and incoming.shape[0] in ROWS and incoming.dtype==weight.dtype==torch.bfloat16
        and tuple(weight.shape)==tuple(spec['shape']) and tuple(weight.shape) in ((21504,5376),(16384,5376))
        and incoming.shape[1]==weight.shape[0] and tuple(incoming.stride())==(incoming.shape[1],1)
        and tuple(weight.stride())==(5376,1))


class Cache(parent.parent.NativeCache):
    def matmul(self,torch,incoming,weight,spec):
        if qualified(self.stats['rank'],incoming,weight,spec,torch):
            self.stats['fast_calls']+=1
            return mm.matmul(torch,incoming,weight,None,tile=TILE)
        self.stats['native_calls']+=1
        return incoming.matmul(weight)


original=parent.parent.native_binding.__wrapped__
native_binding=contextmanager(FunctionType(original.__code__,{**original.__globals__,'Cache':Cache},
    original.__name__,original.__defaults__,original.__closure__))


@contextmanager
def weights(*args,operation,**kwargs):
    parent.parent.numerical_weight_operation(operation)
    with native_binding(*args,operation=operation,**kwargs) as cache:yield cache


def timed_digest(scope,phase):
    began=time.monotonic();result=scope['digest']();seconds=time.monotonic()-began
    scope['report'].setdefault('runtime_digest_profiles',[]).append(dict(repetition=scope['repetition'],phase=phase,CPU_call_seconds=seconds))
    return result


raw_record_optimizer=parent.parent.worker.__globals__['_record_optimizer']


def record_optimizer(scope):
    checked={**scope,'digest':lambda:timed_digest(scope,'after')}
    began=time.monotonic();result=raw_record_optimizer(checked);seconds=time.monotonic()-began
    scope['report'].setdefault('runtime_optimizer_validation_profiles',[]).append(dict(
        repetition=scope['repetition'],CPU_call_seconds=seconds,includes_optimizer_completion_waits=True))
    return result


BEFORE='before_update_digest=digest()'
AFTER="before_update_digest=_timed_digest(locals(),'before')"


def source():
    original=parent.parent.source();assert original.count(BEFORE)==1
    changed=original.replace(BEFORE,AFTER,1);assert changed.replace(AFTER,BEFORE,1)==original
    return changed


namespace={**parent.worker.__globals__,'_resident':SimpleNamespace(binding=weights),
    '_record_stage_profile':parent.parent.worker.__globals__['_record_stage_profile'],
    '_timed_digest':timed_digest,'_record_optimizer':record_optimizer}
exec(compile(source(),__file__+':same_training_with_qualified_GPU4_matrix_call','exec'),namespace)
worker=namespace['rank_main']
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')


def rank_source():
    original=inspect.getsource(parent.parent.rank_main)
    before='selective_fast_VJP=False';after="selective_fast_VJP=(int(os.environ['LOCAL_RANK'])==4)"
    assert original.count(before)==1
    changed=original.replace(before,after,1);assert changed.replace(after,before,1)==original
    return changed


namespace={**parent.parent.rank_main.__globals__,'owned_rank':owned_rank}
exec(compile(rank_source(),__file__+':same_local_binding_actual_GPU4_dispatch_flag','exec'),namespace)
bound_rank=namespace['rank_main']
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_rank':bound_rank},'rank_main')


def validator_source():
    original=parent.validator_source();before="plan['selective_fast_VJP'] is False";after="plan['selective_fast_VJP'] is True"
    assert original.count(before)==1
    changed=original.replace(before,after,1);assert changed.replace(after,before,1)==original
    return changed


namespace={**parent.validate_actual.__globals__,'_GPU_MLP':GPU_MLP}
exec(compile(validator_source(),__file__+':same_caps_objective_qualified_GPU4_VJP','exec'),namespace)
_current_validate=namespace['validate_plan']
METADATA=parent.METADATA|{'selective_fast_VJP','fresh_cache47_control_plan','fresh_cache47_control_readout',
    'GPU4_frozen_VJP_operation','GPU4_frozen_VJP_tile','fresh_global_attention_operation','profile_runtime_diagnostics'}


def unchanged_recipe(plan,previous):
    assert set(plan)-set(previous)<=METADATA
    assert all(plan.get(k)==value for k,value in previous.items() if k not in METADATA),'Unapproved GPU4 VJP recipe change'
    assert previous['token_GPU_MLP']==plan['token_GPU_MLP']==list(GPU_MLP)


def qualified_operation(reference):
    proof=parent.parent.reference(reference)
    assert proof['complete'] and proof['passed'] and proof['native_FP64_and_zero_all_passed']
    assert proof['policy']==operation.POLICY and not proof['model_loop_gain_proven']
    matches=[row for row in proof['tiles'] if row['tile']==list(TILE)];assert len(matches)==1
    tile=matches[0]
    assert tile['all_full_and_tail_FP64_and_zero_passed'] and tile['shortlisted']
    job=parent.parent.reference(proof['job'])
    for module in (mm,mm.parent):
        path=str(Path(module.__file__).resolve());assert job['source_sha256'][path]==base.sha(path)
    return proof


def validate_plan(plan):
    previous=parent.parent.reference(plan['fresh_cache47_control_plan']);control_audit.closed_validate(previous)
    unchanged_recipe(plan,previous)
    assert plan['capture_actual_GPU4_VJP_incomings'] is False and plan['profile_runtime_diagnostics'] is True
    assert plan['GPU4_frozen_VJP_tile']==list(TILE)
    qualified_operation(plan['GPU4_frozen_VJP_operation'])
    attention=parent.parent.reference(plan['fresh_global_attention_operation'])
    assert attention['complete'] and attention['passed'] and attention['both_architectures_fixed_FP64_and_actual_model_samples_passed']
    control=parent.parent.reference(plan['fresh_cache47_control_readout']);assert control['passed'] and control['measured_loop_MFU_percent']<50
    return _current_validate(plan)


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


if __name__=='__main__':main()
