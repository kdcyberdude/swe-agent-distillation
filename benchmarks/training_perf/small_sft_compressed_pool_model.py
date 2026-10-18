"""Scope the existing model's backward allocations to a lossless private pool."""
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import threading

import small_sft_compressed_pool as backend


@contextmanager
def binding(torch, *, output, library_path):
    original = torch.autograd.backward
    pool = None
    handle = None
    depth = 0
    state = dict(rank=int(os.environ.get('LOCAL_RANK','0')), calls=[],
                 physical_pool_cap_bytes=4*2**30, hooks_restored=False)
    path = Path(output)/f"rank{state['rank']}.compressed-pool.json"

    def save():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=2, allow_nan=False)+'\n')

    def inventory():
        native = torch.cuda.memory_stats()
        full = torch.cuda.memory_snapshot(include_traces=False)
        private = pool.snapshot(include_traces=False)
        indexed = {s['address']:s for s in full}
        assert sum(s['total_size'] for s in full)==native['reserved_bytes.all.current']
        assert all(s['address'] in indexed and indexed[s['address']]['total_size']==s['total_size'] for s in private)
        external = backend.stats(handle)
        # These physical bytes are already included in native reserved memory.
        assert sum(s['total_size'] for s in private)==external['live_bytes']
        return dict(native_reserved=native['reserved_bytes.all.current'],
                    native_reserved_peak=native['reserved_bytes.all.peak'],
                    native_allocated=native['allocated_bytes.all.current'],
                    num_alloc_retries=native['num_alloc_retries'], num_ooms=native['num_ooms'],
                    pool_segments=len(private), pool=external)

    def backward(*args, **kwargs):
        nonlocal pool, handle, depth
        if depth:
            raise RuntimeError('Reentrant backward is outside this pool experiment')
        if pool is None:
            handle = backend.library(library_path)
            assert all(v==0 for v in backend.stats(handle).values())
            allocation = torch.cuda.memory.CUDAPluggableAllocator(str(library_path),
                'compressed_pool_alloc', 'compressed_pool_free')
            pool = torch.cuda.MemPool(allocation.allocator(), use_on_oom=False)
            state['library_sha256'] = hashlib.sha256(Path(library_path).read_bytes()).hexdigest()
        row = dict(caller_thread=threading.get_ident(), before=inventory(), completed=False)
        state['calls'].append(row)
        save()
        depth = 1
        try:
            with torch.autograd.set_multithreading_enabled(False), torch.cuda.use_mem_pool(pool):
                result = original(*args, **kwargs)
            row['completed'] = True
            return result
        except BaseException as error:
            row['error'] = type(error).__name__+': '+str(error)
            raise
        finally:
            depth = 0
            row['after'] = inventory()
            save()

    torch.autograd.backward = backward
    try:
        yield state
    finally:
        failing = sys.exc_info()[0] is not None
        assert torch.autograd.backward is backward
        torch.autograd.backward = original
        state['hooks_restored'] = True
        if pool is not None:
            state['before_close'] = inventory()
            torch.cuda.synchronize()
            del pool
            gc.collect()
            torch.cuda.empty_cache()
            state['final'] = backend.stats(handle)
            clean = state['final']
            state['passed'] = (all(row['completed'] for row in state['calls'])
                and clean['verified_allocations']>0
                and all(clean[k]==0 for k in ('live_bytes','live_allocations','cleanup_errors','rejected_allocations','last_CUDA_status'))
                and all(row['after']['num_alloc_retries']==row['after']['num_ooms']==0 for row in state['calls']))
        else:
            state['passed'] = not torch.cuda.is_initialized()
            state['CLI_only'] = True
        state['exception_in_flight'] = failing
        state['scope'] = 'Diagnostic backward storage only. Native reserved already includes this private pool. Existing combined native plus eight external-store peak gate retains original23/30GiB caps. No numerical, performance, quality or MFU promotion from this report.'
        save()
        if not failing and not state['passed']:
            raise RuntimeError('Backward pool cleanup or allocation gate failed')
