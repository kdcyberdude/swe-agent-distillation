"""Bounded all-six host/device transfer diagnostic; no model or MFU claim."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def summarize(rows,size,iterations,mode):
    assert len(rows)==6 and {r['rank'] for r in rows}==set(range(6))
    seconds=max(r['stop_monotonic'] for r in rows)-min(r['start_monotonic'] for r in rows)
    multiplier=2 if mode=='duplex' else 1
    per_rank=size*iterations*multiplier
    return dict(mode=mode,seconds=seconds,total_bytes=per_rank*6,
        aggregate_GBps=per_rank*6/seconds/1e9,effective_GBps_per_GPU=per_rank/seconds/1e9,
        directional_GBps_per_GPU=per_rank/seconds/1e9/multiplier,rows=rows)


def rank_main(plan,output):
    rank=int(os.environ['LOCAL_RANK']);parent=os.getppid()
    assert ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0)==0 and os.getppid()==parent
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s copy worker')))
    signal.alarm(120)
    import torch
    import torch.distributed as dist
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.cuda.set_device(rank)
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
    properties=torch.cuda.get_device_properties(rank)
    assert str(properties.uuid).lower().removeprefix('gpu-')==plan['GPU_UUIDs'][rank].lower().removeprefix('gpu-')
    assert torch.version.git_version==plan['torch_commit']
    torch.cuda.set_per_process_memory_fraction(4*2**30/properties.total_memory)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    size=plan['bytes_per_buffer'];assert size==2**30 and plan['iterations']==8
    device=torch.device('cuda',rank)
    source=torch.empty(size,device=device,dtype=torch.uint8)
    source.random_(0,256,generator=torch.Generator(device=device).manual_seed(313+rank))
    destination=torch.empty_like(source)
    host_input=torch.empty(size,dtype=torch.uint8,pin_memory=True)
    host_output=torch.empty_like(host_input,pin_memory=True)
    host_input.copy_(source);host_output.copy_(source);destination.copy_(host_input)
    assert torch.equal(source,destination) and torch.equal(host_input,host_output)
    d2h,h2d=torch.cuda.Stream(),torch.cuda.Stream()
    report=dict(rank=rank,uuid=str(properties.uuid),bytes_per_buffer=size,
        source_seed=313+rank,torch_commit=torch.version.git_version,torch_version=torch.__version__,
        CUDA_version=torch.version.cuda,arms=[],complete=False,MFU_qualified=False)
    path=output/f'rank{rank}.copies.json'
    for mode in ('D2H','H2D','duplex'):
        for repetition in range(3):
            torch.cuda.synchronize();dist.barrier();torch.cuda.synchronize()
            start=time.monotonic();ready=torch.cuda.Event(enable_timing=True);ready.record()
            stops=[]
            for selected,stream in ((mode!='H2D',d2h),(mode!='D2H',h2d)):
                if not selected:continue
                with torch.cuda.stream(stream):
                    stream.wait_event(ready)
                    for _ in range(plan['iterations']):
                        if stream is d2h:host_output.copy_(source,non_blocking=True)
                        else:destination.copy_(host_input,non_blocking=True)
                    stop=torch.cuda.Event(enable_timing=True);stop.record();stops.append(stop)
            for stop in stops:stop.synchronize()
            ended=time.monotonic()
            row=dict(rank=rank,mode=mode,repetition=repetition,start_monotonic=start,stop_monotonic=ended,
                GPU_elapsed_seconds=max(ready.elapsed_time(stop) for stop in stops)/1000,
                full_D2H_bytes_verified=torch.equal(host_input,host_output),
                full_H2D_bytes_verified=torch.equal(source,destination))
            assert row['full_D2H_bytes_verified'] and row['full_H2D_bytes_verified']
            report['arms'].append(row);write(path,report)
            gathered=[None]*6;dist.all_gather_object(gathered,row)
            if rank==0:write(output/f'{mode}.rep{repetition}.json',summarize(gathered,size,plan['iterations'],mode))
    torch.cuda.synchronize();dist.barrier();dist.destroy_process_group()
    report.update(complete=True,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
        streams_joined=all(stop.query() for stop in stops))
    write(path,report);signal.alarm(0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank',action='store_true');args=parser.parse_args()
    plan=json.loads(args.plan.read_text())
    for path,digest in plan['source_sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs'] and len(plan['GPU_UUIDs'])==6
    if args.rank:return rank_main(plan,args.output)
    args.output.mkdir(parents=True,exist_ok=False)
    command=[str(Path(sys.executable).with_name('torchrun')),'--standalone','--nproc-per-node=6','--',
        str(Path(__file__).resolve()),'--plan',str(args.plan.resolve()),'--output',str(args.output.resolve()),'--rank']
    with (args.output/'torchrun.log').open('w') as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=150)
    assert result.returncode==0
    rows=[json.loads((args.output/f'rank{rank}.copies.json').read_text()) for rank in range(6)]
    assert all(r['complete'] and len(r['arms'])==9 and r['streams_joined'] for r in rows)
    summaries=[json.loads(p.read_text()) for p in sorted(args.output.glob('*.rep*.json'))]
    write(args.output/'result.json',dict(schema='large_sft_all6_host_transfer_screen_v1',passed=True,
        simultaneous_GPUs=6,complete=True,source_sha256=plan['source_sha256'],summaries=summaries,
        model_or_MFU_qualification=False,scope=__doc__))


if __name__=='__main__':main()
