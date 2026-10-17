"""Approved bounded CPU NVCC check; never imports Torch or launches a kernel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time


def run(output, manifest):
    here=Path(__file__).resolve().parent
    root=here.parents[4]
    native=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_qat_device_v2/native_marlin')
    output.mkdir(parents=True,exist_ok=True);began=time.monotonic();rows=[]
    source=here/'compile_tile.cu'
    sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,here/'qat_tile.cuh',Path(__file__)]}
    sources.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in native.rglob('*') if p.is_file()})
    def bound():
        resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
    for cc in (89,120):
        path=output/f'qat_tile_sm{cc}.o'
        command=['/usr/local/cuda/bin/nvcc','--threads','1','-std=c++17',f'-arch=sm_{cc}',
            '-I'+str(native),'-I'+str(root/'benchmarks/.venv/lib/python3.12/site-packages/torch/include'),
            '--resource-usage','-c',str(source),'-o',str(path)]
        remaining=30-(time.monotonic()-began)
        if remaining<=0:raise TimeoutError('Approved total compile slot exhausted')
        try:
            result=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=remaining,preexec_fn=bound,
                env=os.environ|{'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MAX_JOBS':'1'})
            row=dict(target=cc,command=command,returncode=result.returncode,stdout=result.stdout.decode(errors='replace'),stderr=result.stderr.decode(errors='replace'))
        except subprocess.TimeoutExpired as error:
            row=dict(target=cc,command=command,timed_out=True,stdout=(error.stdout or b'').decode(errors='replace'),stderr=(error.stderr or b'').decode(errors='replace'))
        if path.exists():row['object_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(row)
        manifest.write_text(json.dumps(dict(CPU_only=True,Torch_imports=0,CUDA_initialized=False,total_seconds=time.monotonic()-began,
            CPU_affinity=sorted(os.sched_getaffinity(0)),RAM_per_process_limit_bytes=2*1024**3,source_sha256=sources,checks=rows),indent=2)+'\n')
        if row.get('timed_out'):break
    print(json.dumps(rows,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    a=p.parse_args();run(a.output,a.manifest)
