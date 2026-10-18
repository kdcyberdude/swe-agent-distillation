"""Finite CUDA stream-alias canary, without model or useful-SFT work.

A short sleeping kernel models an occupied queue. Every probe stream waits
only for the blocker's BEGIN event, then adds exact BF16 constants. Compare
cross-stream completion latency against an explicit END-dependency control.
This diagnoses possible queue serialization, not NCCL or training speed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time


def validate_plan(plan):
    assert plan['connections'] in (8,32)
    assert plan['physical_gpus']==[0,3,4] and len(plan['GPU_UUIDs'])==6
    assert plan['streams']==24 and plan['passes']==2
    assert plan['sleep_cycles']==20_000_000 and plan['worker_seconds']==120
    return plan


def configured_environment(plan,current):
    validate_plan(plan)
    return {**current,'CUDA_DEVICE_MAX_CONNECTIONS':str(plan['connections']),
        'CUDA_DEVICE_MAX_COPY_CONNECTIONS':str(plan['connections']),
        'LARGE_SFT_WORK_QUEUE_READY':str(plan['connections']),
        'LARGE_SFT_WORK_QUEUE_PID':str(os.getpid())}


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def run(plan,output):
    # main() execs a fresh interpreter with the requested environment before
    # importing Torch. The queue's PID/process-group/resource ownership survives.
    import torch
    assert not torch.cuda.is_initialized()
    assert all(os.environ[k]==str(plan['connections']) for k in
        ('CUDA_DEVICE_MAX_CONNECTIONS','CUDA_DEVICE_MAX_COPY_CONNECTIONS','LARGE_SFT_WORK_QUEUE_READY'))
    assert os.getpid()==int(os.environ['LARGE_SFT_WORK_QUEUE_PID'])
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s work-queue canary')))
    signal.alarm(plan['worker_seconds']);began=time.monotonic();output.mkdir(parents=True,exist_ok=True)
    report=dict(schema='large_sft_work_queue_canary_v1',complete=False,connections=plan['connections'],
        environment={k:os.environ[k] for k in ('CUDA_DEVICE_MAX_CONNECTIONS','CUDA_DEVICE_MAX_COPY_CONNECTIONS')},
        original_PID_preserved_after_exec=os.getpid(),source_sha256=plan['source_sha256'],records=[],
        torch_version=torch.__version__,torch_git_version=torch.version.git_version,torch_CUDA_version=torch.version.cuda,
        actual_SFT_FLOPs_credited=0,training_performance_qualified=False,scope=__doc__)
    for card in plan['physical_gpus']:
        torch.cuda.set_device(card);device=torch.device('cuda',card)
        props=torch.cuda.get_device_properties(card)
        assert str(props.uuid).replace('GPU-','')==plan['GPU_UUIDs'][card].replace('GPU-','')
        torch.cuda.set_per_process_memory_fraction(1*2**30/props.total_memory,card)
        streams=[torch.cuda.Stream(device=device) for _ in range(plan['streams'])]
        assert len({s.cuda_stream for s in streams})==len(streams)
        values=[torch.ones(256,device=device,dtype=torch.bfloat16) for _ in streams]
        results=[torch.empty_like(v) for v in values]
        for stream,value,result in zip(streams,values,results):
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):torch.add(value,1,out=result)
        torch.cuda._sleep(1);torch.cuda.synchronize(card)
        rows=[]
        def visit(blocker,probe,dependent,attempt):
            begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            done=torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(streams[blocker]):
                begin.record();torch.cuda._sleep(plan['sleep_cycles']);end.record()
            with torch.cuda.stream(streams[probe]):
                streams[probe].wait_event(end if dependent else begin)
                torch.add(values[probe],1,out=results[probe]);done.record()
            done.synchronize();end.synchronize()
            assert torch.equal(results[probe].cpu(),torch.full((256,),2,dtype=torch.bfloat16))
            blocker_ms=begin.elapsed_time(end);latency_ms=begin.elapsed_time(done)
            assert blocker_ms>0 and latency_ms>=0
            if dependent:assert latency_ms>=blocker_ms*.99
            rows.append(dict(attempt=attempt,blocker=blocker,probe=probe,explicit_end_dependency=dependent,
                blocker_ms=blocker_ms,probe_completion_latency_ms=latency_ms,latency_over_blocker=latency_ms/blocker_ms))
        pairs=[(a,b) for a in range(len(streams)) for b in range(len(streams)) if a!=b]
        for attempt in range(plan['passes']):
            for blocker,probe in pairs if attempt==0 else reversed(pairs):visit(blocker,probe,False,attempt)
            for blocker in range(len(streams)):visit(blocker,(blocker+1)%len(streams),True,attempt)
        torch.cuda.synchronize(card)
        record=dict(physical_gpu=card,runtime_uuid=str(props.uuid),stream_handles=[s.cuda_stream for s in streams],
            rows=rows,all_exact_constants=True,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(card),
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(card))
        assert record['peak_GPU_reserved_bytes']<=1*2**30
        report['records'].append(record);write(output/'result.json',report)
        del values,results,streams
    report.update(complete=True,passed=True,seconds=time.monotonic()-began)
    write(output/'result.json',report);signal.alarm(0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate_plan(json.loads(args.plan.read_text()))
    for name,digest in plan['source_sha256'].items():
        with Path(name).open('rb') as handle:assert hashlib.file_digest(handle,'sha256').hexdigest()==digest,name
    assert 'torch' not in sys.modules,'Configure CUDA before any Torch import'
    if os.environ.get('LARGE_SFT_WORK_QUEUE_READY')!=str(plan['connections']):
        os.execve(sys.executable,[sys.executable,str(Path(__file__).resolve()),'--plan',str(args.plan),'--output',str(args.output)],
            configured_environment(plan,os.environ))
    run(plan,args.output)


if __name__=='__main__':main()
