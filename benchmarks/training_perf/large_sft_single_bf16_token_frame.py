"""Single-BF16 global products in the original cached token frame.

Keep FP32 statistics, persistent dK/dV accumulation and query256 traversal.
The full-operation reference is the separately screened single-product kernel.
The parent's unused full-model control callbacks retain their original math.
"""
try:
    from . import large_sft_global_native_pack_layer as parent
    from . import large_sft_single_bf16_global as single
except ImportError:
    import large_sft_global_native_pack_layer as parent
    import large_sft_single_bf16_global as single


def transform(original):
    assert original.count(single.BEFORE)==1 and single.AFTER not in original
    changed=original.replace(single.BEFORE,single.AFTER,1)
    assert changed.replace(single.AFTER,single.BEFORE,1)==original
    return changed


SEAMS=(
    ('step=attention.compile_step(current.source(),operation.__globals__)',
     'step=attention.compile_step(_single_transform(current.source()),operation.__globals__)'),
    ('native_step=attention.compile_step(_native_pack.source(),',
     'native_step=attention.compile_step(_single_transform(_native_pack.source()),'),
)


def source():
    original=parent.provider_source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original,'Original statistics/state/cursor/accumulation source inverse'
    return changed


_scope={**parent._scope,'_single_transform':transform}
exec(compile(source(),__file__+':single_product_token_frame','exec'),_scope)
provider=_scope['provider']
