"""Native callback guards reject invalid requests without a CUDA context."""
import os
from pathlib import Path

import torch

try:
    from . import small_sft_compressed_pool as candidate
except ImportError:
    import small_sft_compressed_pool as candidate


def test_native_guards_preserve_zero_live_allocations_without_CUDA():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert not torch.cuda.is_initialized()
    handle = candidate.library(Path(os.environ['SMALL_SFT_COMPRESSED_POOL_LIBRARY']))
    assert all(value==0 for value in candidate.stats(handle).values())
    assert handle.compressed_pool_alloc(0,0,None) is None
    assert handle.compressed_pool_alloc(2**31+1,0,None) is None
    # Unknown pointers must never reach CUDA unmap/free, including null.
    handle.compressed_pool_free(None,0,73,0x1234)
    actual = candidate.stats(handle)
    assert actual==dict(live_bytes=0,peak_bytes=0,live_allocations=0,
                       verified_allocations=0,cleanup_errors=1,
                       rejected_allocations=2,last_CUDA_status=0)
    assert not torch.cuda.is_initialized()
