"""Representative compression-grant, raw-bit, view, stream and thread lifetime gate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extension',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(visible)!=1 or not visible[0].startswith('GPU-'):
        raise ValueError('One queue-owned CUDA device required')
    import torch
    import small_sft_compressible as storage
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(6*2**30/torch.cuda.get_device_properties(0).total_memory)
    warm = torch.empty(1,device='cuda')
    extension = storage.load(args.extension)
    assert extension.stats()['live_allocations']==0
    arena = storage.Arena(extension)
    heads = 4 if torch.cuda.get_device_capability()[0]==8 else 1
    specifications = [('scratch',(2,heads,2048,32212),torch.bfloat16),
                      ('dk',(heads,32212,512),torch.float32),
                      ('dv',(heads,32212,512),torch.float32)]
    for key,shape,dtype in specifications:
        arena.get(torch,key,shape,dtype)
    allocated = dict(extension.stats())
    assert allocated['live_allocations']==allocated['verified_compressed_allocations']==3
    records = []

    def check_bits():
        for key,shape,dtype in specifications:
            tensor = arena.get(torch,key,shape,dtype)
            words = tensor.view(torch.int16 if dtype==torch.bfloat16 else torch.int32).view(-1)
            tensor.zero_()
            assert not bool(words.count_nonzero())
            checked = 0
            for start in range(0,words.numel(),2**22):
                stop = min(start+2**22,words.numel())
                index = torch.arange(start,stop,device='cuda',dtype=torch.int64)
                if dtype==torch.bfloat16:
                    expected = ((index*17+13)&65535).to(torch.int16)
                else:
                    expected = (index*1664525+1013904223).to(torch.int32)
                    if start==0:
                        expected[:10] = torch.tensor([0,-2147483648,1065353216,-1082130432,
                            2139095040,-8388608,2143289345,-4194303,2139095041,-8388607],device='cuda',dtype=torch.int32)
                words[start:stop].copy_(expected)
                assert torch.equal(words[start:stop],expected)
                checked += stop-start
            records.append(dict(key=key,shape=shape,dtype=str(dtype),checked_words=checked,
                                checked_bytes=checked*tensor.element_size(),all_bits_equal=True,all_zero_roundtrip=True))
    check_bits()
    # Closing an arena releases only its references; a surviving tensor view
    # keeps the DLPack owner and physical allocation alive.
    view = arena.tensors['scratch'].view(-1)[:4096]
    arena.close();gc.collect()
    assert extension.stats()['live_allocations']==1
    view.zero_();assert not bool(view.count_nonzero())
    holder = [view]
    del view
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(holder.clear).result(timeout=15)
    gc.collect()
    assert extension.stats()['live_allocations']==extension.stats()['live_bytes']==0
    assert extension.stats()['cleanup_errors']==0
    # The final owner can disappear while another stream still reads its data.
    # The storage deleter waits for that context before unmapping.
    transient = torch.from_dlpack(extension.allocate([16,512],False))
    observed = torch.empty_like(transient)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        transient.fill_(3.25)
        observed.copy_(transient)
    del transient
    gc.collect()
    assert torch.equal(observed,torch.full_like(observed,3.25))
    final = dict(extension.stats())
    assert final['live_allocations']==final['live_bytes']==final['cleanup_errors']==0
    stats = torch.cuda.memory_stats()
    assert stats['num_alloc_retries']==stats['num_ooms']==0
    assert stats['reserved_bytes.all.peak']+final['peak_bytes']<=6*2**30
    args.output.mkdir(parents=True,exist_ok=False)
    report = dict(passed=True,GPU_UUID=visible[0],capability=list(torch.cuda.get_device_capability()),
        extension_sha256=hashlib.sha256(args.extension.read_bytes()).hexdigest(),
        records=records,allocated=allocated,final=final,Torch_allocator=stats,
        view_retains_owner=True,foreign_thread_final_release=True,asynchronous_stream_release_safe=True,
        scope='Representative original head4/head1 T32212 P/dS and dK/dV allocation sizes. Every handle readback granted generic compression; full integer-bit roundtrip includes allBF16bits and FP32zeros/infinities/NaNpayloads. Last-view/foreign-thread/async-stream lifetime and combinedexternal+Torch6GiB budget pass. No attention integration, performance or MFU claim.')
    (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,checked_bytes=sum(r['checked_bytes'] for r in records),external_peak_bytes=final['peak_bytes'],cleanup_errors=0)))


if __name__ == '__main__':
    main()
