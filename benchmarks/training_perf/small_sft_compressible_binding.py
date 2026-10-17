"""Own lossless compressed attention scratch for one selected six-rank worker."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time

import small_sft_compressible as storage
import small_sft_gradient_layout as provider

_active = None


def create(torch, *, enabled=False, tile=None):
    # The runner loads providers under a private module name. Storage belongs
    # to the canonical context module imported by the outer worker.
    import small_sft_compressible_binding as owner
    if enabled is not True or tile not in (2,4) or owner._active is None:
        raise ValueError('Explicit selected six-rank compressed-storage binding required')
    arena, state = owner._active
    if state['provider'] is not None:
        raise RuntimeError('One private attention provider per worker required')
    result = provider.build(torch,column_output=False,arena=arena,register=True)
    state['provider'] = result.proof
    return result.attention


@contextmanager
def binding(torch, *, output, extension_path):
    global _active
    if _active is not None:
        raise RuntimeError('Nested compressed attention storage')
    rank = int(os.environ.get('LOCAL_RANK','0'))
    extension_path = Path(extension_path)
    extension = storage.load(extension_path)
    arena = storage.Arena(extension,rank=rank)
    cap = (30 if rank in (0,1,5) else 23)*2**30
    state = dict(rank=rank,provider=None,allocation_cap_bytes=cap,
                 extension_sha256=hashlib.sha256(extension_path.read_bytes()).hexdigest(),
                 scope='Allocation-only P/dS BF16 and dK/dV FP32 scratch. Original full products, stores, casts, schedule and objective retained. Torch peak plus external physical handle peak must fit original quota. No sustained MFU or quality claim.')
    _active = arena, state
    try:
        yield state
    finally:
        state['external_before_close'] = extension.stats()
        state['torch_allocator'] = {key:torch.cuda.memory_stats().get(key) for key in
            ('allocated_bytes.all.peak','reserved_bytes.all.peak','num_alloc_retries','num_ooms')} if torch.cuda.is_initialized() else None
        started = time.monotonic()
        arena.close()
        state['cleanup_seconds'] = time.monotonic()-started
        state['external_after_close'] = extension.stats()
        _active = None
        stats = state['torch_allocator']
        state['combined_reserved_peak_upper_bytes'] = (stats['reserved_bytes.all.peak'] if stats else 0)+state['external_after_close']['peak_bytes']
        clean = state['external_after_close']
        state['passed'] = (state['provider'] is not None and clean['verified_compressed_allocations']==3
                           and clean['live_bytes']==clean['live_allocations']==clean['cleanup_errors']==0
                           and state['combined_reserved_peak_upper_bytes']<=cap
                           and stats is not None and stats['num_alloc_retries']==stats['num_ooms']==0)
        path = Path(output);path.mkdir(parents=True,exist_ok=True)
        (path/f'rank{rank}.compressed-attention.json').write_text(json.dumps(state,indent=2)+'\n')
        # CLI help constructs the contexts but never initializes CUDA or a provider.
        if stats is not None and not state['passed']:
            raise RuntimeError('Compressed attention ownership or original combined memory gate failed')
