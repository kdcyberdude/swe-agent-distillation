"""Reuse the native fused probability parts in token-range global forward.

The token prototype reused a backward body which repacked its debug FP32 P
in forward. Use the original native high/residual outputs directly, exactly
as the full current forward does; debug probability storage can be omitted.
Backward, GEMMs, masks, export tree and reduction order remain unchanged.
"""
try:
    from . import large_sft_native_backward_kv_attention as parent
except ImportError:
    import large_sft_native_backward_kv_attention as parent


def source():
    original=parent.source()
    before='''            if not backward:
                high, low = pack(p.reshape(batch, groups * length, nkeys))
'''
    after='''            if not backward:
                if fused_probability:
                    high=ph.reshape(batch,groups*length,nkeys)
                    low=pl.reshape(batch,groups*length,nkeys)
                else:high, low = pack(p.reshape(batch, groups * length, nkeys))
'''
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed
