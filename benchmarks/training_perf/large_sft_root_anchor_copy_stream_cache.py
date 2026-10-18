"""Isolate copy-stream allocation under the corrected matched allocator setup.

Keep qualified root math, active-document ownership and field reuse. Original
side-stream allocation orders writes naturally; consumer record_stream guards
reuse. This needs fresh exact-root, gradient and memory evidence.
"""
from contextlib import contextmanager

try:
    from . import large_sft_root_anchor_cache_v3 as parent
except ImportError:
    import large_sft_root_anchor_cache_v3 as parent


@contextmanager
def binding(*,debug=True):
    base=parent.parent.parent
    assert not base.BOUND
    original=base.Roots.read_host
    with parent.binding(debug=debug) as proof:
        compute_owned=base.Roots.read_host
        base.Roots.read_host=original
        proof.update(H2D_allocation_stream='copy',copy_waits_for_previous_compute_uses=False,
            copy_allocation_safety='Allocation stream orders writes; consumer record_stream guards reuse')
        try:yield proof
        finally:
            assert base.Roots.read_host is original
            base.Roots.read_host=compute_owned
