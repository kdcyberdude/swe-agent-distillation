"""Measure caller-thread pool coverage across native autograd accumulation."""
import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import threading

import torch
from torch.utils.checkpoint import checkpoint

import small_sft_compressed_pool as backend


def branched(device, inspect):
    retained = []

    class Join(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x*1

        @staticmethod
        def backward(ctx, incoming):
            inspect('engine_accumulated', incoming)
            # Keeping every branch output alive forces an independent sum.
            assert all(incoming.data_ptr()!=t.data_ptr() for t in retained)
            return incoming

    class Branch(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, scale):
            ctx.scale = scale
            return x*scale

        @staticmethod
        def backward(ctx, incoming):
            result = incoming*ctx.scale
            retained.append(result)
            inspect('branch', result)
            return result, None

    x = torch.ones(65536, device=device, dtype=torch.bfloat16, requires_grad=True)
    shared = Join.apply(x)
    loss = sum(Branch.apply(shared, scale).sum() for scale in (2, 3, 5))
    return x, loss, retained


def failure(device, inspect):
    class Fail(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x*1

        @staticmethod
        def backward(ctx, incoming):
            inspect('before_expected_failure', incoming.clone())
            raise RuntimeError('expected pool scope cleanup test')

    x = torch.ones(64, device=device, requires_grad=True)
    return Fail.apply(x).sum()


def cpu_check():
    assert not torch.cuda.is_initialized()
    previous = torch.autograd.is_multithreading_enabled()
    seen = []
    x, loss, retained = branched('cpu', lambda phase, t: seen.append(phase))
    with torch.autograd.set_multithreading_enabled(False):
        loss.backward()
        assert not torch.autograd.is_multithreading_enabled()
    assert bool((x.grad==10).all()) and len(retained)==3
    assert seen.count('engine_accumulated')==1
    try:
        with torch.autograd.set_multithreading_enabled(False):
            failure('cpu', lambda *a: None).backward()
    except RuntimeError as error:
        assert str(error)=='expected pool scope cleanup test'
    else:
        raise AssertionError('expected failure did not propagate')
    assert torch.autograd.is_multithreading_enabled()==previous
    assert not torch.cuda.is_initialized()
    return dict(passed=True, branch_gradient=10, independent_engine_sum=True,
                exception_propagation_and_mode_restoration=True, CUDA_initialized=False)


def gpu_check(library):
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    assert len(visible)==1 and visible[0].startswith('GPU-')
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
    handle = backend.library(library)
    assert all(v==0 for v in backend.stats(handle).values())
    allocator = torch.cuda.memory.CUDAPluggableAllocator(str(library),
        'compressed_pool_alloc', 'compressed_pool_free')
    pool = torch.cuda.MemPool(allocator.allocator(), use_on_oom=False)
    caller = threading.get_ident()
    previous = torch.autograd.is_multithreading_enabled()
    rows = []

    def contains(tensor):
        pointer = tensor.data_ptr()
        return any(s['address']<=pointer<s['address']+s['total_size']
                   for s in pool.snapshot(include_traces=False))

    def inspect(phase, tensor):
        rows.append(dict(phase=phase, thread=threading.get_ident(),
                         in_pool=contains(tensor)))

    # Establish the ordinary worker, then prove repeated complete graph scopes.
    for serial in (False, True, True, True):
        start = len(rows)
        x, loss, retained = branched('cuda', inspect)
        with torch.autograd.set_multithreading_enabled(not serial):
            with torch.cuda.use_mem_pool(pool) if serial else nullcontext():
                loss.backward()
        assert bool((x.grad==10).all())
        current = rows[start:]
        assert len(current)==4 and all(r['in_pool']==serial for r in current)
        if serial:
            assert all(r['thread']==caller for r in current)
            assert contains(x.grad)
        del x, loss, retained
        assert torch.autograd.is_multithreading_enabled()==previous

    replay = []
    def body(x):
        square = x*x
        replay.append(dict(thread=threading.get_ident(), in_pool=contains(square)))
        return square.relu()

    x = torch.ones(65536, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    loss = checkpoint(body, x, use_reentrant=False).sum()
    with torch.autograd.set_multithreading_enabled(False), torch.cuda.use_mem_pool(pool):
        loss.backward()
    assert bool((x.grad==2).all()) and contains(x.grad)
    assert len(replay)==2 and not replay[0]['in_pool'] and replay[1]['in_pool']
    assert replay[1]['thread']==caller
    del x, loss

    loss = failure('cuda', inspect)
    start = len(rows)
    try:
        with torch.autograd.set_multithreading_enabled(False), torch.cuda.use_mem_pool(pool):
            loss.backward()
    except RuntimeError as error:
        assert str(error)=='expected pool scope cleanup test'
    else:
        raise AssertionError('expected failure did not propagate')
    assert rows[start]['in_pool'] and rows[start]['thread']==caller
    del loss
    outside = torch.ones(65536, device='cuda')
    assert not contains(outside)
    del outside
    start = len(rows)
    x, loss, retained = branched('cuda', inspect)
    loss.backward()
    assert bool((x.grad==10).all()) and all(not r['in_pool'] for r in rows[start:])
    assert torch.autograd.is_multithreading_enabled()==previous
    del x, loss, retained

    torch.cuda.synchronize()
    native = torch.cuda.memory_stats()
    full = torch.cuda.memory_snapshot(include_traces=False)
    private = pool.snapshot(include_traces=False)
    indexed = {s['address']:s for s in full}
    assert sum(s['total_size'] for s in full)==native['reserved_bytes.all.current']
    covered = sum(s['total_size'] for s in private if s['address'] in indexed)
    assert all(indexed[s['address']]['total_size']==s['total_size'] for s in private if s['address'] in indexed)
    stats = backend.stats(handle)
    combined = native['reserved_bytes.all.current']+stats['live_bytes']-covered
    assert combined<=8*2**30
    assert native['num_alloc_retries']==native['num_ooms']==0
    del pool
    gc.collect()
    torch.cuda.empty_cache()
    final = backend.stats(handle)
    assert final['verified_allocations']>0
    assert final['live_bytes']==final['live_allocations']==final['cleanup_errors']==final['rejected_allocations']==0
    return dict(passed=True, GPU_UUID=visible[0], caller_thread=caller, callbacks=rows,
                checkpoint_forward_and_replay=replay, physical_combined_upper_bytes=combined,
                native=native, before_cleanup=stats, final=final,
                library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                scope='Toy coverage and cleanup only; no timing, NCCL, model numerical, quality or MFU claim.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-check', action='store_true')
    parser.add_argument('--library', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert args.cpu_check or args.library is not None
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    result = cpu_check() if args.cpu_check else gpu_check(args.library)
    (args.output/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(passed=result['passed'], scope=result.get('scope', 'CPU regression'))), flush=True)
