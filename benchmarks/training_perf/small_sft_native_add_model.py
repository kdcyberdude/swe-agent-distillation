"""Scope native addition outputs during the unchanged fixed-fixture backward."""
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import traceback

import small_sft_compressed_pool as backend
import small_sft_native_add_pool as selector

TOKENS = (32140,32101,32212,32142,32078,32157)


@contextmanager
def binding(torch, *, output, library_path, compressed_library_path):
    original = torch.autograd.backward
    rank = int(os.environ.get('LOCAL_RANK','0'))
    assert 0<=rank<6
    pool = native = handle = None
    depth = 0
    state = dict(rank=rank,selected_elements=TOKENS[rank]*1536,calls=[],hooks_restored=False,
        physical_pool_cap_bytes=4*2**30,
        counter_schema=['callbacks','add_out','add_inplace','selected','closed','active','max_active','errors'])
    path = Path(output)/f'rank{rank}.native-add-pool.json'

    def save():
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(state,indent=2,allow_nan=False)+'\n')

    def inventory():
        memory = torch.cuda.memory_stats()
        full = torch.cuda.memory_snapshot(include_traces=False)
        private = pool.snapshot(include_traces=False)
        indexed = {s['address']:s for s in full}
        assert sum(s['total_size'] for s in full)==memory['reserved_bytes.all.current']
        assert all(s['address'] in indexed and indexed[s['address']]['total_size']==s['total_size'] for s in private)
        physical = backend.stats(handle)
        assert sum(s['total_size'] for s in private)==physical['live_bytes']
        return dict(native_reserved=memory['reserved_bytes.all.current'],
            native_reserved_peak=memory['reserved_bytes.all.peak'],native_allocated=memory['allocated_bytes.all.current'],
            num_alloc_retries=memory['num_alloc_retries'],num_ooms=memory['num_ooms'],
            pool_segments=len(private),pool=physical)

    def backward(*args, **kwargs):
        nonlocal pool,native,handle,depth
        if depth: raise RuntimeError('Reentrant backward is outside this storage experiment')
        if native is None:
            handle = backend.library(compressed_library_path)
            native = selector.library(library_path)
            assert all(v==0 for v in backend.stats(handle).values()) and selector.stats(native)==[0]*8
            allocation = torch.cuda.memory.CUDAPluggableAllocator(str(compressed_library_path),
                'compressed_pool_alloc','compressed_pool_free')
            pool = torch.cuda.MemPool(allocation.allocator(),use_on_oom=False)
            state.update(pool_id=list(pool.id),library_sha256=hashlib.sha256(Path(library_path).read_bytes()).hexdigest(),
                compressed_library_sha256=hashlib.sha256(Path(compressed_library_path).read_bytes()).hexdigest())
        row = dict(completed=False,caller_thread=threading.get_ident(),before=inventory(),
            multithreading_before=torch.autograd.is_multithreading_enabled())
        state['calls'].append(row)
        save()
        status = native.native_add_pool_enable(state['selected_elements'],torch.cuda.current_device(),*pool.id)
        if status:
            row['configuration_error'] = status
            save()
            raise RuntimeError('Native addition callback configuration failed')
        depth = 1
        primary = None
        try:
            result = original(*args,**kwargs)
            row['completed'] = True
        except BaseException as error:
            primary = error
            row['primary_error'] = type(error).__name__+': '+str(error)
            row['primary_traceback'] = traceback.format_exc()
            save()
            raise
        finally:
            depth = 0
            row['disable_status'] = native.native_add_observer_disable()
            row['counters'] = selector.stats(native)
            row['multithreading_after'] = torch.autograd.is_multithreading_enabled()
            try:
                row['after'] = inventory()
            except Exception as error:
                row['inventory_error'] = type(error).__name__+': '+str(error)
            counts = row['counters']
            row['passed'] = (row['completed'] and row['disable_status']==0
                and counts[3]==counts[4]>0 and counts[5]==counts[7]==0 and counts[6]==1
                and row['multithreading_before']==row['multithreading_after']
                and 'after' in row and row['after']['num_alloc_retries']==row['after']['num_ooms']==0
                and row['after']['pool']['peak_bytes']<=state['physical_pool_cap_bytes']
                and all(row['after']['pool'][k]==0 for k in
                    ('cleanup_errors','rejected_allocations','last_CUDA_status')))
            save()
            if primary is None and not row['passed']:
                raise RuntimeError('Native addition storage gate failed before optimizer: '+json.dumps(row))
        return result

    torch.autograd.backward = backward
    try:
        yield state
    finally:
        failing = sys.exc_info()[0] is not None
        assert torch.autograd.backward is backward
        torch.autograd.backward = original
        state['hooks_restored'] = True
        if handle is not None and not failing:
            state['before_close'] = inventory()
            torch.cuda.synchronize()
            pool = None
            gc.collect()
            torch.cuda.empty_cache()
            state['final'] = backend.stats(handle)
            clean = state['final']
            state['passed'] = (bool(state['calls']) and all(v['passed'] for v in state['calls'])
                and clean['verified_allocations']>0 and all(clean[k]==0 for k in
                ('live_bytes','live_allocations','cleanup_errors','rejected_allocations','last_CUDA_status')))
        elif handle is not None:
            state['passed'] = False
            state['cleanup_deferred_after_primary_failure'] = True
        else:
            state['CLI_only'] = True
            state['passed'] = not torch.cuda.is_initialized() and not failing
        state['scope'] = 'Fixed six-document diagnostic. Only matching out-of-place BF16 add outputs use native thread-filtered pool scopes; native engine mode, graph, arithmetic and full products unchanged. Native reserved already includes private pool; original combined23/30GiB gate remains in qualified eight-store owner. No model speed, quality or MFU qualification from this receipt.'
        save()
        if not failing and not state['passed']:
            raise RuntimeError('Native addition pool cleanup gate failed')
