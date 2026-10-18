"""Native hidden-size additions on retained dense and sparse BF16 operands."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import small_sft_compressed_pool as backend


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
    path = args.capture/'12288.safetensors'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = json.loads((args.capture/'metadata.json').read_text())
    assert metadata['12288']['completed'] and digest==metadata['12288']['sha256']
    tensors = load_file(str(path))
    host = [tensors[name].contiguous() for name in ('inputs', 'incoming')]
    assert all(t.shape==(1,32212,1536) and t.dtype==torch.bfloat16 and bool(torch.isfinite(t).all()) for t in host)
    del tensors
    handle = backend.library(args.library)
    assert all(v==0 for v in backend.stats(handle).values())
    allocation = torch.cuda.memory.CUDAPluggableAllocator(str(args.library),
        'compressed_pool_alloc', 'compressed_pool_free')
    pool = torch.cuda.MemPool(allocation.allocator(), use_on_oom=False)
    native = [t.cuda() for t in host]
    with torch.cuda.use_mem_pool(pool):
        compressed = [t.cuda() for t in host]
    pairs = dict(dense=(0,0), sparse=(1,1), mixed=(0,1))
    references = {name:(host[a].float()+host[b].float()) for name,(a,b) in pairs.items()}
    native_bits = {name:torch.add(native[a],native[b]).view(torch.uint8).cpu()
                   for name,(a,b) in pairs.items()}
    cases = {}
    for label in ('control_before', 'compressed', 'control_after'):
        operands = compressed if label=='compressed' else native
        current = {}
        for name,(a,b) in pairs.items():
            def execute():
                for _ in range(16):
                    result = torch.add(operands[a], operands[b])
                return result

            def run():
                if label=='compressed':
                    with torch.cuda.use_mem_pool(pool):
                        return execute()
                return execute()

            value = run()
            represented = value.cpu()
            assert torch.equal(represented.view(torch.uint8), native_bits[name])
            error = represented.float()-references[name]
            relative = float(error.norm()/references[name].norm())
            peak_relative = float(error.abs().max()/references[name].abs().max())
            assert bool(torch.isfinite(represented).all()) and relative<=.01 and peak_relative<=.10
            del value, represented, error
            run(); run()
            torch.cuda.synchronize()
            events, walls = [], []
            for _ in range(7):
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start = time.perf_counter()
                begin.record(); value = run(); end.record(); end.synchronize()
                events.append(begin.elapsed_time(end)/1000/16)
                walls.append((time.perf_counter()-start)/16)
                del value
            current[name] = dict(relative_L2=relative, peak_relative_error=peak_relative,
                                 native_bit_equal=True, event_seconds=events, wall_seconds=walls)
        cases[label] = current
    stats = torch.cuda.memory_stats()
    before = backend.stats(handle)
    # Double-counting the pool is conservative here and remains below 8GiB.
    combined_upper = stats['reserved_bytes.all.peak']+before['peak_bytes']
    assert combined_upper<=8*2**30 and stats['num_alloc_retries']==stats['num_ooms']==0
    del operands, compressed, native, pool
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    final = backend.stats(handle)
    assert final['verified_allocations']>0
    assert final['live_bytes']==final['live_allocations']==final['cleanup_errors']==final['rejected_allocations']==0
    result = dict(passed=True, GPU_UUID=os.environ['CUDA_VISIBLE_DEVICES'],
                  capability=list(torch.cuda.get_device_capability()), input_sha256=digest,
                  shape=list(host[0].shape), active_incoming_rows=int(host[1].ne(0).any(-1).sum()),
                  cases=cases, additions_per_sample=16, samples_per_case=7,
                  physical_combined_peak_conservative_upper_bytes=combined_upper,
                  before_cleanup=before, final=final,
                  library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
                  scope='Native torch.add only, same retained operands. Compressed inputs and outputs give a component screen; graph coverage, mixed native/pool inputs, RMS, model synchronization and memory pressure are excluded. No layer-count projection or model/MFU claim.')
    (args.output/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(passed=True, cases=cases)), flush=True)
