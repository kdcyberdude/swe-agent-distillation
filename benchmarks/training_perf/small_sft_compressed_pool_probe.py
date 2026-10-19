"""Bounded raw-bit, pool lifetime, stream, worker-routing and accounting probe."""
import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import threading

import small_sft_compressed_pool as backend


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(visible)!=1 or not visible[0].startswith('GPU-'):
        raise ValueError('One queue-owned GPU UUID required')
    args.output.mkdir(parents=True,exist_ok=False)
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
    handle = backend.library(args.library)
    assert all(value==0 for value in backend.stats(handle).values())
    allocation = torch.cuda.memory.CUDAPluggableAllocator(str(args.library),
        'compressed_pool_alloc','compressed_pool_free')
    pool = torch.cuda.MemPool(allocation.allocator(),use_on_oom=False)
    pool_id = pool.id
    rows = []
    callbacks = []

    def segments():return pool.snapshot(include_traces=False)

    def contains(pointer):
        return any(s['address']<=pointer<s['address']+s['total_size'] for s in segments())

    def account(phase):
        native = torch.cuda.memory_stats()
        full = torch.cuda.memory_snapshot(include_traces=False)
        private = segments()
        indexed = {s['address']:s for s in full}
        assert sum(s['total_size'] for s in full)==native['reserved_bytes.all.current']
        covered = sum(s['total_size'] for s in private if s['address'] in indexed)
        assert all(indexed[s['address']]['total_size']==s['total_size']
                   for s in private if s['address'] in indexed)
        external = backend.stats(handle)
        assert external['live_bytes']>=covered
        combined = native['reserved_bytes.all.current']+external['live_bytes']-covered
        assert combined<=8*2**30
        assert native['num_alloc_retries']==native['num_ooms']==0
        assert external['cleanup_errors']==external['rejected_allocations']==0
        rows.append(dict(phase=phase,native_reserved=native['reserved_bytes.all.current'],
                         pool_snapshot_bytes=sum(s['total_size'] for s in private),
                         pool_bytes_already_in_native=covered,physical_combined_upper_bytes=combined,
                         external=external,pool_segments=private))
        (args.output/'partial.json').write_text(json.dumps(dict(
            completed_phase=phase,accounting=rows,autograd_callbacks=callbacks),indent=2)+'\n')

    host = torch.arange(65536,dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    fbits = torch.tensor([0,1,0x80000000,0x7f800000,0xff800000,0x7fc01234,
                         0x00010000,0x3f800000],dtype=torch.int64).to(torch.uint32)
    with torch.cuda.use_mem_pool(pool):
        raw = torch.empty_like(host,device='cuda');raw.copy_(host)
        f32 = torch.empty_like(fbits.view(torch.float32),device='cuda');f32.copy_(fbits.view(torch.float32))
    assert contains(raw.data_ptr()) and contains(f32.data_ptr())
    assert torch.equal(raw.view(torch.uint8).cpu(),host.view(torch.uint8))
    assert torch.equal(f32.view(torch.uint8).cpu(),fbits.view(torch.uint8))
    assert raw[::3].untyped_storage().data_ptr()==raw.untyped_storage().data_ptr()
    account('raw_all_65536_BF16_and_F32_payloads')

    # A new CPU thread must not inherit the caller's pool. Keep its tensor live
    # until the pointer is checked against the private pool snapshot.
    other = []
    def ordinary_thread():other.append(torch.ones(2**20,device='cuda'))
    with torch.cuda.use_mem_pool(pool):
        thread = threading.Thread(target=ordinary_thread)
        thread.start();thread.join(timeout=10)
    assert not thread.is_alive() and len(other)==1 and not contains(other[0].data_ptr())
    outside = torch.ones(2**20,device='cuda')
    assert not contains(outside.data_ptr())

    # Allocator stream tracking must prevent early reuse after the last Python
    # reference is dropped while a different CUDA stream still uses the tensor.
    side = torch.cuda.Stream()
    with torch.cuda.use_mem_pool(pool):
        temporary = torch.full((2**20,),3.5,device='cuda')
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            copied = temporary.clone()
            temporary.record_stream(side)
        del temporary
        replacement = torch.full((2**20,),7.,device='cuda')
    torch.cuda.current_stream().wait_stream(side)
    assert bool((copied==3.5).all()) and bool((replacement==7.).all())
    account('cross_stream_early_reference_drop')

    class Twice(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,local_pool):
            ctx.local_pool=local_pool
            return x*2

        @staticmethod
        def backward(ctx,incoming):
            with torch.cuda.use_mem_pool(pool) if ctx.local_pool else nullcontext():
                result = torch.empty_like(incoming)
                torch.mul(incoming,2,out=result)
                callbacks.append(dict(explicit_callback_pool=ctx.local_pool,
                    caller_thread=threading.get_ident(),allocated_in_pool=contains(result.data_ptr())))
            return result,None

    caller = threading.get_ident()
    for explicit in (False,True):
        x = torch.ones(65536,device='cuda',requires_grad=True)
        y = Twice.apply(x,explicit)
        # Test caller-only and callback-only routing independently. Recording
        # the same pool twice, including from different threads, is forbidden.
        with nullcontext() if explicit else torch.cuda.use_mem_pool(pool):
            y.sum().backward()
        assert bool((x.grad==2).all())
        del x,y
        account('autograd_callback_scope' if explicit else 'autograd_caller_scope')
    assert callbacks[1]['allocated_in_pool']
    account('autograd_worker_explicit_callback_routing')
    # Standard Torch storage ownership, rather than persistent scratch aliases,
    # must keep returned tensors valid after the Python pool handle is deleted.
    del copied,replacement,outside,other
    torch.cuda.synchronize()
    del pool
    gc.collect()
    assert torch.equal(raw.view(torch.uint8).cpu(),host.view(torch.uint8))
    assert torch.equal(f32.view(torch.uint8).cpu(),fbits.view(torch.uint8))
    del raw,f32
    gc.collect()
    torch.cuda.synchronize();torch.cuda.empty_cache()
    final = backend.stats(handle)
    assert final['verified_allocations']>0 and final['peak_bytes']>0
    assert final['live_bytes']==final['live_allocations']==final['cleanup_errors']==final['rejected_allocations']==0
    result = dict(passed=True,GPU_UUID=visible[0],capability=list(torch.cuda.get_device_capability()),
        library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),pool_id=pool_id,
        all_BF16_bit_patterns=65536,F32_signed_zero_and_NaN_payloads=True,
        views_and_prior_outputs_immutable=True,cross_stream_lifetime=True,
        tensors_survive_pool_handle_deletion=True,caller_thread=caller,autograd_callbacks=callbacks,
        accounting=rows,final=final,allocator_environment=os.environ.get('PYTORCH_ALLOC_CONF'),
        scope='Standalone capability only. Original4GiB external-pool/8GiB combined limits. No global allocator change, math/backend/model changes, timing benefit, training quality or MFU claim. Parent backward pool routing is measured, not assumed; explicit callback routing mandatory.')
    (args.output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(passed=True,UUID=visible[0],callbacks=callbacks,final=final)),flush=True)
