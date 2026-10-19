"""Approved CPU-only original FP8 callback compilation and native PTX pins."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
CACHE=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-qwen-32k-mirage-functional-shard11-native030-20261016-v2/worker/cache/TRITON_CACHE_DIR'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output,manifest):
    here=Path(__file__).parent.resolve();output.mkdir(parents=True,exist_ok=True)
    native={};sources={str(p):sha(p) for p in [here/'compile_fp8.cu',here/'qwen_original_fp8.cuh',Path(__file__),Path('/usr/local/cuda/include/cuda_bf16.h')]}
    for metadata in sorted(CACHE.glob('*/_w8a8_triton_block_scaled_mm.json')):
        settings=json.loads(metadata.read_text());cc=settings['target']['arch']
        if cc not in (89,120) or cc in native:continue
        ptx=metadata.with_suffix('.ptx');text=ptx.read_text()
        if ('mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32' not in text or
                'mul.f32' not in text or 'fma.rn.f32' not in text or not settings['enable_fp_fusion']):
            raise ValueError('Native original FP8 compiler arithmetic changed')
        native[cc]=dict(metadata=str(metadata),PTX=str(ptx),FP_fusion=True,
            FP8_MMA='m16n8k32 f32.e4m3.e4m3',scale_accumulation='mulFP32(dot,As) thenfmaFP32(product,Bs,acc)')
        sources.update({str(metadata):sha(metadata),str(ptx):sha(ptx)})
    if set(native)!={89,120}:raise ValueError('Need existing exact native compiler controls for both architectures')
    rows=[]
    def bound():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
    for cc in (89,120):
        obj=output/f'original_FP8_M5_short_fullK_sm{cc}.o'
        command=['/usr/local/cuda/bin/nvcc','--threads','1','-std=c++17',f'-arch=sm_{cc}','--resource-usage','-c',str(here/'compile_fp8.cu'),'-o',str(obj)]
        began=time.monotonic()
        try:
            result=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30,preexec_fn=bound,
                env=os.environ|dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MAX_JOBS='1'))
            row=dict(target=cc,command=command,returncode=result.returncode,stdout=result.stdout.decode(errors='replace'),stderr=result.stderr.decode(errors='replace'))
        except subprocess.TimeoutExpired as error:
            row=dict(target=cc,command=command,timed_out=True,stdout=(error.stdout or b'').decode(errors='replace'),stderr=(error.stderr or b'').decode(errors='replace'))
        row['wall_seconds']=time.monotonic()-began
        if obj.exists():row['object_sha256']=sha(obj)
        rows.append(row)
        manifest.write_text(json.dumps(dict(CPU_only=True,Torch_imports=0,CUDA_initialized=False,native_compiler_controls=native,
            source_sha256=sources,CPU_affinity=sorted(os.sched_getaffinity(0)),RAM_limit_bytes=2*1024**3,timeout_per_target=30,checks=rows),indent=2)+'\n')
    print(json.dumps(rows,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    a=p.parse_args();run(a.output,a.manifest)
