"""Two-update whole-model trial of independently qualified GPU2/GPU4 VJPs."""
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType,SimpleNamespace
import inspect

try:
    from . import large_sft_fresh_GPU4_VJP_model as parent
    from . import large_sft_fresh_GPU2_VJP_probe as operation
except ImportError:
    import large_sft_fresh_GPU4_VJP_model as parent
    import large_sft_fresh_GPU2_VJP_probe as operation

base=parent.base
GPU_MLP=parent.GPU_MLP
STEMS={2:operation.expected_stems(),4:parent.STEMS}
QUALIFIED_SEAMS=[('rank==4','rank in (2,4)'),("spec['stem'] in STEMS","spec['stem'] in _STEMS[rank]")]


def qualified_source():
    original=inspect.getsource(parent.qualified);changed=original
    for before,after in QUALIFIED_SEAMS:
        assert changed.count(before)==1;changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(QUALIFIED_SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


namespace={**parent.qualified.__globals__,'_STEMS':STEMS}
exec(compile(qualified_source(),__file__+':same_layout_checks_two_fixed_domains','exec'),namespace)
qualified=namespace['qualified']


class Cache(parent.Cache):
    matmul=FunctionType(parent.Cache.matmul.__code__,{**parent.Cache.matmul.__globals__,'qualified':qualified},'matmul')


original=parent.native_binding.__wrapped__
native_binding=contextmanager(FunctionType(original.__code__,{**original.__globals__,'Cache':Cache},
    original.__name__,original.__defaults__,original.__closure__))
original_weights=parent.weights.__wrapped__
weights=contextmanager(FunctionType(original_weights.__code__,{**original_weights.__globals__,'native_binding':native_binding},
    original_weights.__name__,original_weights.__defaults__,original_weights.__closure__))
worker=FunctionType(parent.worker.__code__,{**parent.worker.__globals__,'_resident':SimpleNamespace(binding=weights),'__doc__':__doc__},'rank_main')
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')

RANK_BEFORE="selective_fast_VJP=(int(os.environ['LOCAL_RANK'])==4)"
RANK_AFTER="selective_fast_VJP=(int(os.environ['LOCAL_RANK']) in (2,4))"


def rank_source():
    original=parent.rank_source();assert original.count(RANK_BEFORE)==1
    changed=original.replace(RANK_BEFORE,RANK_AFTER,1);assert changed.replace(RANK_AFTER,RANK_BEFORE,1)==original
    return changed


namespace={**parent.bound_rank.__globals__,'owned_rank':owned_rank}
exec(compile(rank_source(),__file__+':actual_two_card_dispatch_flags','exec'),namespace)
bound_rank=namespace['rank_main']
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_rank':bound_rank},'rank_main')

METADATA={'GPU4_VJP_control_plan','GPU4_VJP_control_readout','GPU2_frozen_VJP_operation'}


def qualified_operation(reference):
    proof=parent.parent.parent.reference(reference)
    assert proof['complete'] and proof['passed'] and proof['native_FP64_and_zero_all_passed'] and proof['physical_gpu']==2
    assert proof['policy']==operation.POLICY and proof['selected_tile_only']==list(parent.TILE)
    assert len(proof['tiles'])==1
    tile=proof['tiles'][0];assert tile['tile']==list(parent.TILE) and tile['shortlisted'] and tile['all_full_and_tail_FP64_and_zero_passed']
    assert not proof['model_loop_gain_proven'] and proof['tail_timing_credit']==0
    job=parent.parent.parent.reference(proof['job'])
    for module in (parent.mm,parent.mm.parent):
        path=str(Path(module.__file__).resolve());assert job['source_sha256'][path]==base.sha(path)
    return proof


def validate_plan(plan):
    previous=parent.parent.parent.reference(plan['GPU4_VJP_control_plan']);parent.validate_plan(previous)
    allowed=parent.METADATA|METADATA
    assert set(plan)-set(previous)<=allowed
    assert all(plan.get(key)==value for key,value in previous.items() if key not in allowed),'Two-card VJP trial must preserve recipe and bounds'
    control=parent.parent.parent.reference(plan['GPU4_VJP_control_readout'])
    assert control['passed'] and control['timing_instrumented'] and not control['MFU_qualified']
    qualified_operation(plan['GPU2_frozen_VJP_operation'])
    checked=parent.validate_plan({key:value for key,value in plan.items() if key not in METADATA})
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


if __name__=='__main__':main()
