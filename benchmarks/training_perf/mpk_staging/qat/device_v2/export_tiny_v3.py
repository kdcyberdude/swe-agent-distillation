"""Approved tiny CPU-only original-QAT input export, with RSS/wall guard."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import time

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
PREP=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
CAPTURE=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-32k-full-input-projection-probe-20261016-v1/worker/capture/common/layer15.pt'
CAPTURE_SHA='7def67b57219551e2c7e0172ae54876ab3a7ae4fb00878765df4df73205e5f2d'


def sha(raw):return hashlib.sha256(raw).hexdigest()


def row_ranges(stream,data_base,record,start_row,num_rows,columns,element_bytes):
    shape=record['shape'];begin,end=record['data_offsets']
    if (len(shape)!=2 or start_row<0 or num_rows<=0 or start_row+num_rows>shape[0] or
            columns<=0 or columns>shape[1] or (end-begin)!=shape[0]*shape[1]*element_bytes):
        raise ValueError('Original tensor byte ranges do not match declared layout')
    raw=[];ranges=[]
    for row in range(start_row,start_row+num_rows):
        position=data_base+begin+row*shape[1]*element_bytes
        stream.seek(position);value=stream.read(columns*element_bytes)
        if len(value)!=columns*element_bytes:raise ValueError('Truncated original tensor slice')
        ranges.append(dict(offset=position,bytes=len(value),sha256=sha(value)));raw.append(value)
    return b''.join(raw),ranges


def worker(output):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Tiny export is CPU-only')
    proof=json.loads((PREP/'mpk_cpu/qat/original_header_native_task_contract_v1.json').read_text())
    if sha(CAPTURE.read_bytes())!=CAPTURE_SHA:raise ValueError('Retained full original input capture changed')
    output.mkdir(parents=True,exist_ok=False)
    import torch
    if torch.cuda._initialized:raise ValueError('CUDA was initialized during CPU import')
    def forbid(*args,**kwargs):raise RuntimeError('CUDA tripwire: tiny input export is CPU-only')
    torch.cuda._lazy_init=forbid;torch.cuda.init=forbid;torch.cuda.set_device=forbid
    torch._C._cuda_init=forbid
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    capture=torch.load(CAPTURE,weights_only=True,map_location='cpu',mmap=True)
    x=capture['x']
    if x.device.type!='cpu' or x.dtype!=torch.bfloat16 or tuple(x.shape)!=(1,21504):
        raise ValueError('Require actual full represented layer15 native BF16 input')
    activation=x[0,:128].clone().view(torch.uint8).numpy().tobytes()
    if len(activation)!=256:raise ValueError('Unexpected activation slice size')
    (output/'activation.bf16').write_bytes(activation)
    model=ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors';before=model.stat()
    with model.open('rb') as stream:
        length=struct.unpack('<Q',stream.read(8))[0]
        if length>32*1024*1024:raise ValueError('Unexpected checkpoint header')
        header_raw=stream.read(length)
        if sha(header_raw)!=proof['header_sha256']:raise ValueError('Original sealed checkpoint header changed')
        header=json.loads(header_raw);prefix='model.language_model.layers.15.mlp.down_proj.';tiles=[]
        for tile,start in enumerate((0,64)):
            records={}
            for name,suffix,columns,element_bytes,dtype in [('packed','weight_packed',16,4,'I32'),('scales','weight_scale',4,2,'BF16')]:
                record=header[prefix+suffix]
                if record!=proof['original_tensors'][prefix+suffix] or record['dtype']!=dtype:
                    raise ValueError('Original QAT metadata changed')
                raw,ranges=row_ranges(stream,8+length,record,start,64,columns,element_bytes)
                filename=f'tile{tile}_{name}.bin';(output/filename).write_bytes(raw)
                records[name]=dict(path=filename,shape=[64,columns],dtype=dtype,bytes=len(raw),sha256=sha(raw),original_ranges=ranges)
            tiles.append(dict(tile=tile,layer=15,original_N_start=start,original_K_start=0,M=1,N=64,K=128,files=records))
    after=model.stat()
    if (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns):
        raise ValueError('Source model file identity changed during bounded reads')
    if torch.cuda._initialized:raise ValueError('CUDA initialized during CPU export')
    result=dict(completed=True,CPU_only=True,CUDA_tripwire_installed=True,CUDA_initialized=False,
        full_model_weights_loaded=False,full_checkpoint_sha256_computed=False,
        Torch_CPU_threads=torch.get_num_threads(),CPU_affinity=sorted(os.sched_getaffinity(0)),
        source_checkpoint=dict(path=str(model),device=before.st_dev,inode=before.st_ino,bytes=before.st_size,mtime_ns=before.st_mtime_ns,
            header_sha256=sha(header_raw),header_bytes=len(header_raw),payload_bytes_read=2*(4096+512)),
        capture=dict(path=str(CAPTURE),sha256=CAPTURE_SHA,original_shape=list(x.shape),dtype=str(x.dtype),map_location='cpu',weights_only=True,mmap=True),
        activation=dict(path='activation.bf16',bytes=len(activation),shape=[1,128],dtype='BF16',sha256=sha(activation)),tiles=tiles,
        source_sha256={str(p):sha(p.read_bytes()) for p in [Path(__file__),PREP/'mpk_cpu/qat/original_header_native_task_contract_v1.json',PREP/'mpk_cpu/qat/device_v2/handoff.json']},
        scope='Original tiny represented input/packed weights/scales only; source file identity/header and exact byte-range blob hashes, not whole23GB checkpoint SHA. No model construction, dense serving conversion, nativeGPU repack/control, inference or numerical qualification.')
    (output/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')


def supervisor(output,report):
    env=os.environ|dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAX_JOBS='1')
    command=[sys.executable,str(Path(__file__).resolve()),'worker','--output',str(output)]
    began=time.monotonic();peak=0;aggregate_peak=0;reason=None
    outpath=report.with_suffix('.stdout.txt');errpath=report.with_suffix('.stderr.txt')
    with outpath.open('wb') as out,errpath.open('wb') as err:
        process=subprocess.Popen(command,env=env,stdout=out,stderr=err,start_new_session=True)
        while process.poll() is None:
            try:
                status=Path(f'/proc/{process.pid}/status').read_text()
                rss=int(next(line.split()[1] for line in status.splitlines() if line.startswith('VmRSS:')))*1024
                peak=max(peak,rss)
                parent=Path(f'/proc/{os.getpid()}/status').read_text()
                parent_rss=int(next(line.split()[1] for line in parent.splitlines() if line.startswith('VmRSS:')))*1024
                aggregate_peak=max(aggregate_peak,rss+parent_rss)
            except (OSError,StopIteration):pass
            if aggregate_peak>1024**3 or time.monotonic()-began>30:
                reason='RSS_limit' if aggregate_peak>1024**3 else 'wall_limit';os.killpg(process.pid,signal.SIGKILL);break
            time.sleep(.025)
        code=process.wait(timeout=5)
    result=dict(command=command,returncode=code,termination_reason=reason,wall_seconds=time.monotonic()-began,
        max_observed_child_RSS_bytes=peak,max_observed_aggregate_RSS_bytes=aggregate_peak,
        aggregate_RSS_scope='SingleCPUexportchild plus stdlib supervisor; no model/worker subprocesses are created.',
        CPU_affinity=sorted(os.sched_getaffinity(0)),RSS_limit_bytes=1024**3,wall_limit_seconds=30,
        CUDA_VISIBLE_DEVICES='',source_sha256={str(Path(__file__)):sha(Path(__file__).read_bytes())},output=str(output))
    report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if code or reason:raise SystemExit(code or 1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['worker','supervisor']);p.add_argument('--output',type=Path,required=True);p.add_argument('--report',type=Path)
    a=p.parse_args();worker(a.output) if a.mode=='worker' else supervisor(a.output,a.report)
