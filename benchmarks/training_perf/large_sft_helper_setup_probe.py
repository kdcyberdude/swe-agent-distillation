"""Locate helper setup and pinned-allocation cost without a training/model run."""
import argparse
import cProfile
import hashlib
import io
import json
import os
from pathlib import Path
import pstats
import signal
import time
import weakref

try:
    from . import large_sft_recomputed_KV_frame as helper
except ImportError:
    import large_sft_recomputed_KV_frame as helper


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=json.loads(args.plan.read_text())
    assert plan['physical_gpus']==[1] and plan['worker_seconds']==60 and plan['host_GiB']==8 and plan['GPU_GiB']==4
    for path,digest in plan['source_sha256'].items():
        with Path(path).open('rb') as file:assert hashlib.file_digest(file,'sha256').hexdigest()==digest,path
    assert os.environ['CUDA_VISIBLE_DEVICES']==plan['GPU_UUID']
    import torch
    torch.set_num_threads(1);torch.cuda.set_device(0);device=torch.device('cuda',0)
    props=torch.cuda.get_device_properties(device)
    assert str(props.uuid).lower().removeprefix('gpu-')==plan['GPU_UUID'].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(4*2**30/props.total_memory,0)
    args.output.mkdir(parents=True,exist_ok=False)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60s helper setup probe')));signal.alarm(60)
    report=dict(complete=False,passed=False,records=[],source_sha256=plan['source_sha256'],scope=__doc__,
        MFU_qualified=False,actual_SFT_FLOPs_credited=0,model_admitted=False)
    stream=torch.cuda.Stream(device=device,priority=-1)
    def publish():(args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    began=time.monotonic()
    try:
        with torch.cuda.stream(stream):
            for repetition in range(3):
                for total in (32140,32212):
                    t=time.monotonic();bound=helper.bind(torch,total,device,41);bind_seconds=time.monotonic()-t
                    profile=cProfile.Profile();profile.enable()
                    t=time.monotonic();frame=helper.Frame(torch,total,device,index=41);construct_seconds=time.monotonic()-t
                    profile.disable();out=io.StringIO();pstats.Stats(profile,stream=out).sort_stats('cumulative').print_stats(18)
                    records=[]
                    for size in (2*2**20,total*512*2*2):
                        t=time.monotonic();host=torch.empty(size,dtype=torch.uint8,pin_memory=True);allocate=time.monotonic()-t
                        raw=torch.empty(size,dtype=torch.uint8,device=device)
                        first=torch.cuda.Event(enable_timing=True);last=torch.cuda.Event(enable_timing=True)
                        first.record(stream);t=time.monotonic();host.copy_(raw,non_blocking=True);last.record(stream);last.synchronize()
                        d2h_wall=time.monotonic()-t;d2h_CUDA=first.elapsed_time(last)/1000
                        first.record(stream);t=time.monotonic();raw.copy_(host,non_blocking=True);last.record(stream);last.synchronize()
                        records.append(dict(bytes=size,pinned_allocation_seconds=allocate,D2H_wall_seconds=d2h_wall,D2H_CUDA_seconds=d2h_CUDA,
                            H2D_wall_seconds=time.monotonic()-t,H2D_CUDA_seconds=first.elapsed_time(last)/1000))
                        del raw,host
                    refs=[weakref.ref(frame.k),weakref.ref(frame.v)];frame.k=frame.v=None;frame.closed=True
                    assert all(ref() is None for ref in refs)
                    report['records'].append(dict(repetition=repetition,total=total,bind_seconds=bind_seconds,
                        profiled_constructor_seconds=construct_seconds,constructor_CPU_profile=out.getvalue(),copies=records,
                        constructor_KV_objects_released=True))
                    del bound,frame;publish()
            stream.synchronize()
        report.update(complete=True,passed=True,GPU_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        assert report['GPU_peak_reserved_bytes']<=4*2**30
    except BaseException as error:report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['seconds']=time.monotonic()-began;publish()


if __name__=='__main__':main()
