"""Actual-size GPU byte qualification and bracketed local packet costs."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
from safetensors import safe_open

from small_sft_sparse_wire import CAPACITY,SparseRows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    with safe_open(args.capture,framework='pt',device='cpu') as handle:
        actual = handle.get_tensor('incoming')[:,-12288:].cuda()
    assert actual.shape == (1,12288,1536) and actual.dtype == torch.bfloat16
    source = SparseRows(torch,12288,1536,actual.device)
    target = SparseRows(torch,12288,1536,actual.device)
    checks = []

    def verify(tensor,sequence,label):
        encoded = source.encode(tensor,sequence)
        target.packet.copy_(source.packet)
        restored,decoded = target.decode(sequence)
        assert bool(encoded & decoded) and torch.equal(restored.view(torch.int16),tensor.view(torch.int16))
        checks.append(label)

    verify(actual,1,'retained_actual')
    patterns = torch.zeros_like(actual)
    patterns[:,:43].view(torch.int16).copy_(torch.arange(43*1536,device=actual.device,dtype=torch.int32).to(torch.int16).reshape(1,43,1536))
    verify(patterns,2,'all65536_BF16_patterns')
    patterns.view(torch.int16).fill_(-32768)
    patterns[:,100,5] = 3
    verify(patterns,3,'negative_zero_bitmap_and_stale_rows')
    assert not bool(target.decode(2)[1])
    checks.append('stale_sequence_rejected')
    for bad in (12289,-2):
        verify(actual,4,'restore_before_bad_index_'+str(bad))
        target.indices[0] = bad
        assert not bool(target.decode(4)[1])
    patterns.zero_();patterns[:,:CAPACITY+1] = 1
    assert not bool(source.encode(patterns,5))
    checks.append('overflow_rejected')
    patterns.zero_();patterns[:,:2] = 1
    verify(patterns,6,'two_rows')
    target.indices[1] = target.indices[0]
    assert not bool(target.decode(6)[1])
    checks.append('duplicate_index_rejected')
    dense = torch.empty_like(actual)

    def packet():
        encoded = source.encode(actual,9)
        target.packet.copy_(source.packet)
        _,decoded = target.decode(9)
        return encoded & decoded

    def dense_copy():
        dense.copy_(actual)

    def measure(operation):
        events,walls = [],[]
        for _ in range(2):operation()
        torch.cuda.synchronize()
        for _ in range(7):
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            began = time.perf_counter();start.record();guard = operation();end.record();end.synchronize()
            if guard is not None:assert bool(guard)
            walls.append(time.perf_counter()-began);events.append(start.elapsed_time(end)/1000)
        return dict(event_seconds=events,wall_seconds=walls)

    costs = dict(dense_before=measure(dense_copy))
    costs['packet_roundtrip'] = measure(packet)
    costs['dense_after'] = measure(dense_copy)
    verify(actual,10,'actual_after_timing')
    assert torch.cuda.max_memory_allocated() < 12*2**30
    result = dict(passed=True,GPU_UUID=os.environ['CUDA_VISIBLE_DEVICES'],architecture=list(torch.cuda.get_device_capability()),checks=checks,costs=costs,
        actual_active_rows=int(actual.view(torch.int16).bitwise_and(32767).ne(0).any(-1).sum()),packet_bytes=source.packet.numel(),dense_bytes=actual.numel()*2,
        max_allocated_bytes=torch.cuda.max_memory_allocated(),max_reserved_bytes=torch.cuda.max_memory_reserved(),
        scope='Single-GPU raw-bit storage only. Local uint8 packet copy substitutes for transport; no P2P/global guard reduction/full VJP/model/quality/MFU claim. Wall costs include local guard read.')
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
