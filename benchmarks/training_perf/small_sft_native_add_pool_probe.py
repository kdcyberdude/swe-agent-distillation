"""Prove selective native-add allocation, worker coverage and cleanup on one GPU."""
import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import threading


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--compressed-library', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    assert len(visible)==1 and visible[0].startswith('GPU-')
    import torch
    from torch.utils.checkpoint import checkpoint
    import small_sft_native_add_pool as candidate
    import small_sft_compressed_pool as backend
    from small_sft_compressed_pool_backward import branched
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
    native = candidate.library(args.library)
    handle = backend.library(args.compressed_library)
    assert candidate.stats(native)==[0]*8 and all(v==0 for v in backend.stats(handle).values())
    allocator = torch.cuda.memory.CUDAPluggableAllocator(str(args.compressed_library),
        'compressed_pool_alloc','compressed_pool_free')
    pool = torch.cuda.MemPool(allocator.allocator(), use_on_oom=False)
    caller = threading.get_ident()
    scopes, callbacks = [], []

    def contains(tensor):
        pointer = tensor.data_ptr()
        return any(s['address']<=pointer<s['address']+s['total_size']
                   for s in pool.snapshot(include_traces=False))

    @contextmanager
    def active(label):
        assert native.native_add_pool_enable(65536,0,*pool.id)==0
        try:
            yield
        finally:
            assert native.native_add_observer_disable()==0
            counts = candidate.stats(native)
            assert counts[3]==counts[4] and counts[5]==counts[7]==0
            scopes.append(dict(label=label, counters=counts))

    def inspect(phase, tensor):
        callbacks.append(dict(phase=phase,thread=threading.get_ident(),in_pool=contains(tensor)))

    # The default native worker remains enabled; no dispatch mode or engine hook.
    assert torch.autograd.is_multithreading_enabled()
    x, loss, retained = branched('cuda', inspect)
    loss.backward()
    assert bool((x.grad==10).all()) and all(not row['in_pool'] for row in callbacks)
    del x, loss, retained
    for repetition in range(3):
        begin = len(callbacks)
        x, loss, retained = branched('cuda', inspect)
        with active('native_engine_'+str(repetition)):
            loss.backward()
        rows = callbacks[begin:]
        assert bool((x.grad==10).all()) and contains(x.grad)
        assert all(not row['in_pool'] for row in rows if row['phase']=='branch')
        merged = [row for row in rows if row['phase']=='engine_accumulated']
        assert len(merged)==1 and merged[0]['in_pool'] and merged[0]['thread']!=caller
        assert scopes[-1]['counters'][3]>0
        del x, loss, retained

    raw = torch.arange(65536,dtype=torch.int32).to(torch.uint16).view(torch.bfloat16).cuda()
    zeros = torch.zeros_like(raw)
    reference = torch.add(raw, zeros)
    with active('all_BF16_patterns_and_exclusions'):
        y = torch.add(raw, zeros)
        wrong_shape = torch.add(raw[:32], zeros[:32])
        wrong_dtype = torch.add(raw.float(), zeros.float())
        ordinary = torch.empty_like(raw)
    assert contains(y) and not any(contains(t) for t in (wrong_shape,wrong_dtype,ordinary))
    assert torch.equal(y.view(torch.uint8), reference.view(torch.uint8))
    assert scopes[-1]['counters'][3]==1
    del raw, zeros, reference, y, wrong_shape, wrong_dtype, ordinary

    replay = []
    def body(x):
        summed = x+x
        replay.append(contains(summed))
        return summed*summed
    x = torch.ones(65536,device='cuda',dtype=torch.bfloat16,requires_grad=True)
    loss = checkpoint(body,x,use_reentrant=False).sum()
    with active('nonreentrant_checkpoint'):
        loss.backward()
    assert replay==[False,True] and bool((x.grad==8).all())
    del x, loss

    a = torch.ones(65536,device='cuda',dtype=torch.bfloat16)
    with active('native_exception'):
        try:
            torch.add(a,a,alpha=1+2j)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Expected native BF16/complex-alpha rejection')
    assert scopes[-1]['counters'][3]==1
    outside = torch.add(a,a)
    assert not contains(outside)
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    with active('cross_stream_record_and_early_release'):
        with torch.cuda.stream(producer):
            produced = torch.add(a,a)
        assert contains(produced)
        consumer.wait_stream(producer)
        with torch.cuda.stream(consumer):
            copied = produced.clone()
            produced.record_stream(consumer)
        del produced
        with torch.cuda.stream(producer):
            recycled = torch.add(a,a)
    torch.cuda.current_stream().wait_stream(consumer)
    torch.cuda.current_stream().wait_stream(producer)
    assert bool((copied==2).all()) and bool((recycled==2).all())
    assert not contains(copied) and contains(recycled)
    del a, outside, copied, recycled
    torch.cuda.synchronize()
    memory = torch.cuda.memory_stats()
    private = pool.snapshot(include_traces=False)
    full = torch.cuda.memory_snapshot(include_traces=False)
    indexed = {s['address']:s for s in full}
    assert sum(s['total_size'] for s in private)==backend.stats(handle)['live_bytes']
    assert all(s['address'] in indexed and indexed[s['address']]['total_size']==s['total_size'] for s in private)
    assert memory['num_alloc_retries']==memory['num_ooms']==0
    assert memory['reserved_bytes.all.peak']<=8*2**30
    before_close = backend.stats(handle)
    del pool
    gc.collect()
    torch.cuda.empty_cache()
    final = backend.stats(handle)
    assert final['verified_allocations']>0
    assert all(final[k]==0 for k in ('live_bytes','live_allocations','cleanup_errors','rejected_allocations','last_CUDA_status'))
    result = dict(passed=True,GPU_UUID=visible[0],caller_thread=caller,callbacks=callbacks,scopes=scopes,
        before_close=before_close,final=final,native_reserved_peak=memory['reserved_bytes.all.peak'],
        library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
        compressed_library_sha256=hashlib.sha256(args.compressed_library.read_bytes()).hexdigest(),
        scope='Standalone native-worker selective storage proof only. Raw BF16 native-add bytes, filtering, checkpoint, native exception and cross-stream lifetime/cleanup. No whole-backward pool, serial caller mode, arithmetic replacement, timing, actual-model numerical/state/memory or MFU/quality qualification.')
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
