"""Avoid unused residual planes in the single-product persistent P/dS kernel.

Preserve the original native512-thread FP32 reduction and high-part stores.
Alias low outputs to their high parts only for the screened single-product
caller, which never reads the low values. This is not a dual-product backend.
"""
import inspect
from pathlib import Path

try:
    from . import large_sft_persistent_score_delta as parent
except ImportError:
    import large_sft_persistent_score_delta as parent


SEAMS=(
    ('            *reinterpret_cast<Output*>(pl+base+column)=plo;',
     '            // The single-product caller does not consume pl.'),
    ('            *reinterpret_cast<Output*>(dl+base+column)=dlo;',
     '            // The single-product caller does not consume dl.'),
    ('    auto pl=at::empty_like(ph),dh=at::empty_like(ph),dl=at::empty_like(ph);',
     '    auto pl=ph,dh=at::empty_like(ph),dl=dh;'),
)


def source():
    original=parent.SOURCE;changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original,'Native reduction, masks, high rounding and stores retained'
    return changed


def binding_source():
    original=inspect.getsource(parent.bind.__wrapped__)
    before="name='sft_persistent_score_delta'";after="name='sft_single_BF16_high_PDS'"
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


_scope={**vars(parent),'SOURCE':source()}
exec(compile(binding_source(),__file__+':separate_extension_name','exec'),_scope)


def bind(torch,build_directory):
    # Keep the parent's live build/source directory untouched.
    directory=Path(build_directory).with_name('single_BF16_high_PDS_build_v1')
    return _scope['bind'](torch,str(directory))
