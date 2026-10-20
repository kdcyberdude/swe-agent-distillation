"""Exact v4 decode, bounded frozen-weight reuse and GPU2 host-field lookahead.

Keep all31 activation-cache sites and the original worker/update diagnostics.
Reuse only frozen BF16 matrices, after exact input-row memory recovery.
"""
from contextlib import contextmanager
import inspect,sys,textwrap
from pathlib import Path
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_async_completion_model as parent
    from . import large_sft_fresh_rows_cache32_model as row_setup
    from . import large_sft_fresh_model as original_model
    from . import large_sft_marlin_weight_decode_v4 as decoder
    from . import large_sft_backward_weight_residency as reuse
    from . import large_sft_host_field_lookahead as lookahead
except ImportError:
    import large_sft_fresh_async_completion_model as parent
    import large_sft_fresh_rows_cache32_model as row_setup
    import large_sft_fresh_model as original_model
    import large_sft_marlin_weight_decode_v4 as decoder
    import large_sft_backward_weight_residency as reuse
    import large_sft_host_field_lookahead as lookahead

base=parent.base;reference=row_setup.reference;GPU_MLP=row_setup.OLD_GPU_MLP
SELECTED=tuple(f'model.language_model.layers.{index}.mlp.{kind}_proj'
    for index,kinds in ((0,('gate','up','down')),(1,('gate','up','down')),(2,('gate','up','down')),(3,('gate',))) for kind in kinds)
RESIDENT_BYTES=10*21504*5376*2
old_weights=parent.worker.__globals__['_resident'].binding.__wrapped__
old_binding=old_weights.__globals__['native_binding'].__wrapped__
OriginalCache=old_binding.__globals__['Cache']
native_decode=FunctionType(OriginalCache.decode.__code__,{**OriginalCache.decode.__globals__,'decoder':decoder},'decode')


class NativeCache(OriginalCache):
    decode=native_decode


def reuse_source(name):
    original=textwrap.dedent(inspect.getsource(getattr(reuse.Cache,name)))
    before='super().'+('__init__' if name=='__init__' else name)+'('
    after='_native_'+name+'(self,'
    expected=2 if name=='decode' else 1;assert original.count(before)==expected
    changed=original.replace(before,after);assert changed.replace(after,before)==original
    return changed


scope={**vars(reuse),'_native___init__':NativeCache.__init__,'_native_decode':NativeCache.decode,'_native_report':NativeCache.report}
for name in ('__init__','decode','report'):exec(compile(reuse_source(name),__file__+':same_residency_'+name,'exec'),scope)


class Cache(NativeCache):
    __init__=scope['__init__'];decode=scope['decode'];report=scope['report']
    release_resident_after_join=reuse.Cache.release_resident_after_join


def cache_factory(owner,layers,cap_bytes,rank):
    if rank==2:return Cache(owner,layers,cap_bytes,rank,selected_stems=SELECTED,resident_cap_bytes=RESIDENT_BYTES)
    return NativeCache(owner,layers,cap_bytes,rank)


def release(cache):
    if cache.stats['rank']==2:cache.release_resident_after_join()


def binding_source():
    original=original_model.weight_source()
    before="        cache.values.clear();cache.bytes=0;cache.indices=None;cache.closed=True;cache.stats['restored']=True"
    after='        _release(cache)\n'+before
    assert original.count(before)==1
    changed=original.replace(before,after,1);assert changed.replace(after,before,1)==original
    return changed


namespace={**old_binding.__globals__,'Cache':cache_factory,'_release':release}
exec(compile(binding_source(),__file__+':release_after_original_final_join','exec'),namespace)
native_binding=namespace['binding']
weights=contextmanager(FunctionType(old_weights.__code__,{**old_weights.__globals__,'native_binding':native_binding},
    old_weights.__name__,old_weights.__defaults__,old_weights.__closure__))


def lookahead_source():
    original=inspect.getsource(lookahead.binding.__wrapped__)
    changed=original.replace('enabled=rank!=2','enabled=rank==2',1).replace('if rank==2:','if rank!=2:',1)
    assert changed!=original and changed.replace('if rank!=2:','if rank==2:',1).replace('enabled=rank==2','enabled=rank!=2',1)==original
    return changed


namespace=dict(vars(lookahead));exec(compile(lookahead_source(),__file__+':only_GPU2_lookahead','exec'),namespace)
lookahead_binding=namespace['binding']
make_native=FunctionType(row_setup.make_native.__code__,{**row_setup.make_native.__globals__,'execute_native':parent.native_execution},'make_native')
native_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,'native_execution':make_native},'make_execution')


def make_execution(scope):
    context=lookahead_binding(rank=scope['rank']);proof=context.__enter__()
    scope['report']['GPU2_host_field_lookahead']=proof
    try:execution=native_execution(scope)
    except BaseException:
        context.__exit__(*sys.exc_info());raise
    original=execution.close;closed=False
    def close():
        nonlocal closed
        assert not closed;closed=True
        try:result=original()
        except BaseException:
            context.__exit__(*sys.exc_info());raise
        context.__exit__(None,None,None)
        return result
    execution.close=close
    return execution


worker=FunctionType(parent.worker.__code__,{**parent.worker.__globals__,'_make_execution':make_execution,'_resident':SimpleNamespace(binding=weights)},'rank_main')
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(parent.bound_outer.__code__,{**parent.bound_outer.__globals__,'bound_rank':bound_rank},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_outer':bound_outer},'rank_main')
METADATA={'reuse_control_plan','reuse_control_readout','embedding_rows_operation','decode_v4_operation','decode_reuse_memory_review'}


def validate_plan(plan):
    previous=reference(plan['reuse_control_plan']);parent.validate_plan(previous)
    allowed=parent.parent.IDENTITY|METADATA
    assert set(plan)-set(previous)<=allowed
    assert all(plan.get(key)==value for key,value in previous.items() if key not in allowed),'Preserve original arithmetic,31 caches, stages, objective, Adam, diagnostics and caps'
    assert plan['token_GPU_MLP']==list(GPU_MLP)
    control=reference(plan['reuse_control_readout']);assert control['passed'] and control['actual_packet_completion_GPU_execution_verified']
    rows=reference(plan['embedding_rows_operation']);assert rows['passed'] and rows['all4531_native_scaled_rows_and_release_passed']
    assert rows['frozen_rows']['freed_logical_bytes']==rows['frozen_rows']['measured_requested_byte_decrease_after_CUDA_join']==2767757824
    assert rows['checkpoint']['stat']==plan['checkpoint_identity']['stat'] and rows['checkpoint']['header_sha256']==plan['checkpoint_identity']['header_sha256']
    paths=[str(Path(row_setup.rows.__file__).absolute()),plan['inputs']]
    paths.extend(path for path in rows['source_sha256'] if '/grpo_workstation_lab/adapters/' in path)
    for path in paths:assert plan['source_sha256'][path]==rows['source_sha256'][path]==base.sha(path)
    operation=reference(plan['decode_v4_operation']);assert operation['complete'] and operation['passed'] and operation['all_decode_cost_gates_passed']
    assert operation['native_CUDA_repack_and_BF16_word_semantics_passed'] and operation['maximum_decode_to_current_cost_ratio']==.95
    for key,module in (('tested_decoder_source',decoder),('current_decoder_source',decoder.parent)):
        path=str(Path(module.__file__).absolute());assert operation[key]['path']==path and operation[key]['sha256']==plan['source_sha256'][path]==base.sha(path)
    assert all(row['passed'] and row['ratio']<=.95 for row in operation['costs'])
    memory=reference(plan['decode_reuse_memory_review'])
    assert memory['selected_stems']==list(SELECTED) and memory['resident_bytes']==RESIDENT_BYTES==2312110080
    assert memory['embedding_release_bytes']==2767757824 and memory['lookahead_allowance_bytes']==192*2**20 and memory['scratch_allowance_bytes']==256*2**20
    bound=memory['baseline_peak_allocated_bytes']+memory['external_KV_bytes']+RESIDENT_BYTES-2767757824+448*2**20
    assert memory['conditional_live_bytes']==bound<22*2**30 and not memory['actual_model_memory_qualified']
    checked=parent.validate_plan({key:value for key,value in plan.items() if key not in METADATA})
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
