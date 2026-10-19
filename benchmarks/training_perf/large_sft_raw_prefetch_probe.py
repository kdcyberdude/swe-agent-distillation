"""Six-rank exact-byte raw-slot prefetch test on distinct synthetic payloads."""
import argparse
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

try:
    from . import large_sft_group1_run as group1
    from . import large_sft_raw_prefetch as prefetch
except ImportError:
    import large_sft_group1_run as group1
    import large_sft_raw_prefetch as prefetch

base = group1.base


def run(plan,output):
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    import torch
    import torch.distributed as dist
    rank = int(os.environ['LOCAL_RANK'])
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device('cuda',rank)
    properties = torch.cuda.get_device_properties(device)
    assert str(properties.uuid).lower().removeprefix('gpu-') == UUIDS[rank].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(4*2**30/properties.total_memory,device)
    dist.init_process_group('gloo',timeout=timedelta(seconds=90))
    raw_group = dist.new_group(list(range(6)),backend='nccl',timeout=timedelta(seconds=90))
    output.mkdir(parents=True,exist_ok=True)
    dist.barrier()
    shard_bytes = plan['shard_bytes']
    assert shard_bytes == 32*2**20
    words = shard_bytes//8
    def payload(layer,peer):
        return torch.arange(words,device=device,dtype=torch.int64)+(layer<<40)+(peer<<32)
    transport = base.load(base.RESEARCH/
        'sft31-32k-context-resume-20261011-grouped-owner-transport-v1.py','raw_prefetch_probe_transport')
    cursor = group1.cursor(base.load(base.RESEARCH/
        'sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py','raw_prefetch_probe_cursor'))
    backend = object.__new__(transport.GPUTransport)
    backend.torch,backend.dist,backend.rank,backend.group = torch,dist,rank,raw_group
    backend.owner = SimpleNamespace(device=device,native=SimpleNamespace(clear_native_marlin_gpu_cache=lambda:None))
    backend.failed,backend.selected,backend.rows,backend.collectives = False,None,{},[]
    backend.local = SimpleNamespace()
    backend.cap = 4*2**30
    backend.canonical,backend.layout = {},{}
    # The probe has no FSDP model, and allocates its four slots up front.
    backend.drain = lambda:torch.cuda.synchronize(device)
    backend.buffers = [dict(value=torch.empty(6*shard_bytes,device=device,dtype=torch.uint8),state='RETIRED') for _ in range(4)]
    for slot in backend.buffers:slot['stamp'] = transport.identity(slot['value'])
    for layer in range(60):
        value = payload(layer,rank).view(torch.uint8)
        backend.canonical[layer] = value,transport.identity(value)
        backend.layout[layer] = dict(bytes=6*shard_bytes,shard_bytes=shard_bytes,entries=[])
    def gate(event,error):
        rows = [None]*6
        dist.all_gather_object(rows,(event,None if error is None else repr(error)))
        assert all(r[0] == event and r[1] is None for r in rows),rows
    weights = cursor.GroupWeights(backend,gate,enabled=True)
    checked = 0
    torch.cuda.synchronize(device)
    try:
        with prefetch.scope(torch,weights):
            for phase,layer in weights.cursor.windows:
                weights.begin(phase,layer)
                output_bytes = weights.rows[layer]['output']
                for peer in range(6):
                    actual = output_bytes.narrow(0,peer*shard_bytes,shard_bytes).view(torch.int64)
                    assert torch.equal(actual,payload(layer,peer)),(phase,layer,peer)
                    checked += shard_bytes
                if phase == 'forward':weights.enter_layer(layer)
                else:
                    with weights.recompute():weights.enter_layer(layer)
                    weights.enter_layer(layer)
                    with weights.vjp(layer):pass
                    weights.backward_complete()
                weights.retire()
        assert not backend.rows and all(s['state'] == 'RETIRED' for s in backend.buffers)
        assert [r['layer'] for r in backend.collectives] == list(range(60))+list(range(59,-1,-1))
        result = dict(rank=rank,runtime_uuid=str(properties.uuid),all_raw_bytes_equal=True,
            checked_bytes=checked,windows=120,prefetch=prefetch.REPORTS[0],
            original_all120_collectives_preserved=True,all_slots_retired=True,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(device),passed=True)
        base.write(output/f'rank{rank}.result.json',result)
        dist.barrier()
        if rank == 0:
            ranks = [base.read(output/f'rank{r}.result.json') for r in range(6)]
            base.write(output/'result.json',dict(schema='large_sft_raw_prefetch_transfer_screen_v1',
                ranks=ranks,passed=all(r['passed'] for r in ranks),complete=True,
                source_sha256=plan['source_sha256'],actual_model_weights=False,
                MFU_qualified=False,training_quality_qualified=False,scope=__doc__))
        dist.barrier(group=raw_group)
        dist.destroy_process_group(raw_group)
        dist.destroy_process_group()
    except BaseException as error:
        base.write(output/f'rank{rank}.failure.json',dict(rank=rank,error=repr(error),
            prefetch=prefetch.REPORTS,checked_bytes=checked,passed=False))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank',action='store_true')
    args = parser.parse_args()
    if args.rank:
        run(base.read(args.plan),args.output)
    else:
        for path,digest in base.read(args.plan)['source_sha256'].items():assert base.sha(path) == digest
        subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone',
            '--nnodes=1','--nproc-per-node=6',__file__,'--rank','--plan',str(args.plan),
            '--output',str(args.output)],check=True,timeout=190)
