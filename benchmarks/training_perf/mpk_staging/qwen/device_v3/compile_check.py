"""Coordinator-approved bounded CPU-only SM89/SM120 GDN compilation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time


def run(output,manifest):
    here=Path(__file__).parent.resolve();output.mkdir(parents=True,exist_ok=True)
    source=here/'compile_gdn.cu';header=here/'original_gdn_callback.cuh'
    native=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_qwen_device_v3/native_gdn/fused_gdn_decode_kernel.cu')
    expected='9581d256847b1922b21a54c39086d92da4f402b7310b0e8649e45ec0cae341fe'
    if hashlib.sha256(native.read_bytes()).hexdigest()!=expected:raise ValueError('Native source changed')
    sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,header,here/'lower_native_gdn.py',Path(__file__),native]}
    rows=[]
    def bound():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
    for cc in (89,120):
        path=output/f'original_GDN_FP32_sm{cc}.o'
        command=['/usr/local/cuda/bin/nvcc','--threads','1','-std=c++17',f'-arch=sm_{cc}','--resource-usage','-c',str(source),'-o',str(path)]
        began=time.monotonic()
        try:
            result=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30,preexec_fn=bound,
                env=os.environ|dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MAX_JOBS='1'))
            row=dict(target=cc,command=command,returncode=result.returncode,stdout=result.stdout.decode(errors='replace'),stderr=result.stderr.decode(errors='replace'))
        except subprocess.TimeoutExpired as error:
            row=dict(target=cc,command=command,timed_out=True,stdout=(error.stdout or b'').decode(errors='replace'),stderr=(error.stderr or b'').decode(errors='replace'))
        row['wall_seconds']=time.monotonic()-began
        if path.exists():row['object_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(row)
        manifest.write_text(json.dumps(dict(CPU_only=True,Torch_imports=0,CUDA_initialized=False,source_sha256=sources,
            CPU_affinity=sorted(os.sched_getaffinity(0)),RAM_limit_bytes=2*1024**3,timeout_per_target=30,checks=rows),indent=2)+'\n')
    print(json.dumps(rows,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    a=p.parse_args();run(a.output,a.manifest)
