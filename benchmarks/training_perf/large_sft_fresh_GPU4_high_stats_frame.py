"""Single-product token frame with unused statistics-export low stores removed."""
try:
    from . import large_sft_single_bf16_high_frame as parent
    from . import large_sft_high_softmax_stats as high_stats
    from . import large_sft_pending_KV_epilogue as pending
except ImportError:
    import large_sft_single_bf16_high_frame as parent
    import large_sft_high_softmax_stats as high_stats
    import large_sft_pending_KV_epilogue as pending
BEFORE='exporter=current.exporter.bind('
AFTER='exporter=_single_stats.bind('


def source():
    original=parent.single_frame.source();assert original.count(BEFORE)==1
    changed=original.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1)==original,'Only the single-product frame exporter factory changes'
    return changed


scope={**parent._scope,'_single_stats':high_stats}
exec(compile(source(),__file__+':high_stats_only_single_product_frame','exec'),scope)
_provider=scope['provider']


def high_provider(layer,torch,total,device):
    _,frame=_provider(layer,torch,total,device)
    # Full-operation and dual-product controls retain their original exporters.
    return parent.single.create(torch,enabled=True),frame


def provider(layer,torch,total,device):
    core,frame=high_provider(layer,torch,total,device)
    namespace={**frame.backward_operation.__globals__,'_accumulate':pending.accumulate}
    exec(compile(pending.source(),__file__+':qualified_pending_epilogue_same_high_stats','exec'),namespace)
    frame.backward_operation=namespace['_compute']
    return core,frame
