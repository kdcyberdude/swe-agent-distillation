"""Three concurrent peer pairs: exact bytes and complete backward wire costs."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from safetensors import safe_open

from small_sft_sparse_wire import SparseRows

PARTNERS = {0:2,1:3,2:0,3:1,4:5,5:4}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    rank = int(os.environ['RANK'])
    assert int(os.environ['WORLD_SIZE']) == 6
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl',timeout=timedelta(seconds=60))
    group = None
    for pair in ([0,2],[1,3],[4,5]):
        created = dist.new_group(ranks=pair,backend='nccl',timeout=timedelta(seconds=60))
        if rank in pair:group = created
    with safe_open(args.capture,framework='pt',device='cpu') as handle:
        actual = handle.get_tensor('incoming')[:,-12288:].to(rank)
    source = rank in (2,3,4)
    partner = PARTNERS[rank]
    encoder = SparseRows(torch,12288,1536,actual.device)
    decoder = SparseRows(torch,12288,1536,actual.device)
    received = torch.empty_like(actual)
    sequence = 0

    def exchange(tensor,packed):
        global sequence
        sequence += 1
        guards = []
        if source:
            outgoing = tensor
            if packed:
                guards.append(encoder.encode(outgoing,sequence));outgoing = encoder.packet
            send = dist.isend(outgoing,dst=partner,group=group)
            receive = dist.irecv(decoder.packet if packed else received,src=partner,group=group)
            send.wait();receive.wait()
            if packed:
                result,valid = decoder.decode(sequence);guards.append(valid)
            else:result = received
        else:
            receive = dist.irecv(decoder.packet if packed else received,src=partner,group=group)
            receive.wait()
            if packed:
                result,valid = decoder.decode(sequence);guards.append(valid)
                guards.append(encoder.encode(result,sequence));outgoing = encoder.packet
            else:result = received;outgoing = received
            send = dist.isend(outgoing,dst=partner,group=group);send.wait()
        return result,guards

    def check_guards(guards):
        flag = torch.stack(guards).all().to(torch.int32)
        dist.all_reduce(flag,op=dist.ReduceOp.MIN)
        assert bool(flag),'Global packet guard failed before any update could qualify'

    patterns = torch.zeros_like(actual)
    patterns[:,:43].view(torch.int16).copy_(torch.arange(43*1536,device=actual.device,dtype=torch.int32).to(torch.int16).reshape(1,43,1536))
    patterns[:,100].view(torch.int16).fill_(-32768)
    for tensor in (patterns,actual):
        for packed in (False,True):
            result,guards = exchange(tensor,packed)
            if packed:check_guards(guards)
            torch.cuda.synchronize()
            assert torch.equal(result.view(torch.int16),tensor.view(torch.int16))
            dist.barrier()
    del patterns
    cases = {}
    for label,packed in [('control_before',False),('sparse_packet',True),('control_after',False)]:
        for _ in range(2):
            _,guards = exchange(actual,packed)
            if packed:check_guards(guards)
        events,walls = [],[]
        for _ in range(7):
            dist.barrier();torch.cuda.synchronize()
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            began = time.perf_counter();start.record();guards = []
            for _ in range(20):
                result,current = exchange(actual,packed);guards.extend(current)
            if packed:check_guards(guards)
            end.record();end.synchronize()
            walls.append(time.perf_counter()-began);events.append(start.elapsed_time(end)/1000)
            assert torch.equal(result.view(torch.int16),actual.view(torch.int16))
        cases[label] = dict(event_seconds=events,wall_seconds=walls)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() < 2*2**30
    report = dict(passed=True,rank=rank,partner=partner,source=source,GPU_UUID=os.environ['CUDA_VISIBLE_DEVICES'].split(',')[rank],cases=cases,
        exchanges_per_sample=20,samples_per_case=7,sequence=sequence,packet_bytes=encoder.packet.numel(),dense_bytes=actual.numel()*2,
        actual_active_rows=int(actual.view(torch.int16).bitwise_and(32767).ne(0).any(-1).sum()),max_allocated_bytes=torch.cuda.max_memory_allocated(),
        scope='Transport-only same retained actual tail on all pairs. Echo replaces VJP; no useful-FLOP credit, full-MLP/model/training/MFU claim. Candidate wall includes one global all-rank guard before a hypothetical Adam per20 exchanges. Individual isend/irecv only; full exact BF16 tensor reconstructed.')
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/f'rank{rank}.json').write_text(json.dumps(report,indent=2)+'\n')
    dist.barrier();dist.destroy_process_group()
