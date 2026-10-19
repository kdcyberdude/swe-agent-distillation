"""Scope the existing model's backward allocations to a lossless private pool."""
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

import small_sft_compressed_pool as backend


@contextmanager
def binding(torch, *, output, library_path):
    original = torch.autograd.backward
    pool = None
    handle = None
    depth = 0
    state = dict(rank=int(os.environ.get('LOCAL_RANK','0')), calls=[],
                 pool_ids=[], physical_pool_cap_bytes=4*2**30, hooks_restored=False)
    path = Path(output)/f"rank{state['rank']}.compressed-pool.json"

    def save():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=2, allow_nan=False)+'\n')

    def inventory():
        native = torch.cuda.memory_stats()
        full = torch.cuda.memory_snapshot(include_traces=False)
        private = pool.snapshot(include_traces=False) if pool is not None else []
        indexed = {s['address']:s for s in full}
        assert sum(s['total_size'] for s in full)==native['reserved_bytes.all.current']
        assert all(s['address'] in indexed and indexed[s['address']]['total_size']==s['total_size'] for s in private)
        external = backend.stats(handle)
        # These physical bytes are already included in native reserved memory.
        owned = [s for s in full if s['segment_pool_id'] in state['pool_ids']]
        assert sum(s['total_size'] for s in owned)==external['live_bytes']
        return dict(native_reserved=native['reserved_bytes.all.current'],
                    native_reserved_peak=native['reserved_bytes.all.peak'],
                    native_allocated=native['allocated_bytes.all.current'],
                    num_alloc_retries=native['num_alloc_retries'], num_ooms=native['num_ooms'],
                    pool_segments=len(owned), pool=external)

    def backward(*args, **kwargs):
        nonlocal pool, handle, depth
        if depth:
            raise RuntimeError('Reentrant backward is outside this pool experiment')
        assert pool is None
        row = dict(caller_thread=threading.get_ident(), completed=False,
                   native_before_release=torch.cuda.memory_stats()['reserved_bytes.all.current'])
        started = time.perf_counter()
        torch.cuda.empty_cache()
        row['native_release_seconds'] = time.perf_counter()-started
        if handle is None:
            handle = backend.library(library_path)
            assert all(v==0 for v in backend.stats(handle).values())
            state['library_sha256'] = hashlib.sha256(Path(library_path).read_bytes()).hexdigest()
        allocation = torch.cuda.memory.CUDAPluggableAllocator(str(library_path),
            'compressed_pool_alloc', 'compressed_pool_free')
        pool = torch.cuda.MemPool(allocation.allocator(), use_on_oom=False)
        state['pool_ids'].append(list(pool.id))
        row['before'] = inventory()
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
            row['traceback'] = traceback.format_exc()
            raise
        finally:
            depth = 0
            row['after'] = inventory()
            save()
            # Tensors retain live mappings. Dropping this phase's handle makes
            # inactive segments freeable before the next ordinary forward.
            started = time.perf_counter()
            pool = None
            torch.cuda.empty_cache()
            row['pool_release_seconds'] = time.perf_counter()-started
            row['after_release'] = inventory()
            save()

    torch.autograd.backward = backward
    try:
        yield state
    finally:
        failing = sys.exc_info()[0] is not None
        assert torch.autograd.backward is backward
        torch.autograd.backward = original
        state['hooks_restored'] = True
        if handle is not None:
            state['before_close'] = inventory()
            torch.cuda.synchronize()
            pool = None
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
        state['scope'] = 'Diagnostic backward storage with explicit native-cache release before backward and tensor-owned phase-pool release after backward. Both release costs are inside backward timing. Native reserved includes all live phase pools; original23/30GiB combined caps remain. No numerical, performance, quality or MFU promotion from this report.'
        save()
        if not failing and not state['passed']:
            raise RuntimeError('Backward pool cleanup or allocation gate failed')
