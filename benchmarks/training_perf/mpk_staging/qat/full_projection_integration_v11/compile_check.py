"""Approved bounded CPU-only SM89/SM120 original128thread native CTA compilation."""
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
    source=here/'compile.cu';header=here/'gemma31b_native_cta_rows_v11.cuh'
    native=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_qat_device_v2/native_marlin/marlin_template.h')
    expected='972ffd66fdfb6781dad13daea1167981821a78b86a93d865baa2b3c3ed11cd19'
    if hashlib.sha256(native.read_bytes()).hexdigest()!=expected:raise ValueError('Pinned native source changed')
    sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,header,here/'plan.py',Path(__file__),native]}
    deps=native.parent
    sources.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in deps.rglob('*') if p.is_file()})
    sources.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in here.iterdir() if p.is_file()})
    rows=[]
    def bound():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
    for cc in (89,120):
        path=output/f'native_QAT_integrated_sources_sm{cc}.o'
        command=['/usr/local/cuda/bin/nvcc','--threads','1','-std=c++17','--expt-relaxed-constexpr',f'-arch=sm_{cc}','-I'+str(deps),'-I/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/torch/include','--resource-usage','-c',str(source),'-o',str(path)]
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
    print(json.dumps([dict(target=r['target'],returncode=r.get('returncode'),timed_out=r.get('timed_out',False),wall_seconds=r['wall_seconds']) for r in rows]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    a=p.parse_args();run(a.output,a.manifest)
