"""Shifted full-native MLP caches with prepared-only frozen weight storage.

Keep original two-pass stage operations and selective BF16 VJP math. Replace
only the weight binding, and restore cache13/24 under unchanged original caps.
Actual roots/native gradients/async fit and cost remain required.
"""
import inspect
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_shift20_native_stage as parent
    from . import large_sft_shift20_partial_worker as selection
    from . import large_sft_marlin_resident_cache_v3 as resident
except ImportError:
    import large_sft_shift20_native_stage as parent
    import large_sft_shift20_partial_worker as selection
    import large_sft_marlin_resident_cache_v3 as resident

base=parent.base;stage=parent.stage
NATIVE=selection.NATIVE;FULL=selection.PARTIAL


def validate_plan(plan):
    assert plan['prepared_only_native_cache_candidate'] is True
    parent.validate_plan({**plan,'shift_local20_to_GPU0_native_control':True})
    assert plan['native_full_GPU_MLP']==FULL[plan['physical_gpu']]
    resident.validate_operation(plan['marlin_native_decode_operation'])
    return plan


def operation_source():
    original=inspect.getsource(stage.operation)
    before="        bindings.enter_context(scope['weights'].binding(owner,indices,4*2**30,enabled=True))\n        dispatch=bindings.enter_context(vjp.binding(dict(policy=policy,owner=owner,rank=card)))"
    after="        weight_cache=bindings.enter_context(_resident_binding(policy,owner,indices,4*2**30,rank=card,operation=plan['marlin_native_decode_operation']))\n        dispatch=weight_cache.stats"
    tail="    report.update(all_external_KV_released=True,selective_VJP=dispatch,unique_host_pool_bytes=sum(pool.values[0].untyped_storage().nbytes() for pool in pools.values()))"
    added=tail+"\n    report['marlin_prepared_only_weights']=weight_cache.report()"
    assert original.count(before)==original.count(tail)==1
    changed=original.replace(before,after,1).replace(tail,added,1)
    assert changed.replace(added,tail,1).replace(after,before,1)==original
    return changed


scope={**stage.operation.__globals__,'_resident_binding':resident.binding}
exec(compile(operation_source(),__file__+':same_stage_native_ops_prepared_only_weight_binding','exec'),scope)
operation=scope['operation']
bootstrap=SimpleNamespace(**{**vars(stage._run.__globals__['stage']),'two_documents':operation})
_run=FunctionType(stage._run.__code__,{**stage._run.__globals__,'stage':bootstrap},'run')


def run(plan,output):
    import torch
    with parent.parent.cache.binding() as setup,stage.memory.Meter(torch).binding() as meter,selection.selection(validate_plan(plan)) as selected:
        _run(plan,output,'stage')
    result=base.read(output/'result.json')
    result.update(encoded_allocator_memory=meter.report(),immutable_setup_cache=setup,shifted_local_layer20_native_control=False,
        shift20_partial_cache_candidate=False,prepared_only_native_cache_candidate=True,shift20_cache_site_selection=selected,scope=__doc__)
    base.write(output/'result.json',result)
