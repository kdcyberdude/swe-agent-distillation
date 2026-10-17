"""Coordinator-admitted CPU compilation only; never executes generated code."""
from pathlib import Path
import hashlib
import json
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
M=Path('/alex/gemma_swe_artifacts/mirage_inference_20261015/mirage')
OUT=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_e2b_elementwise_v3')
OUT.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
record={'scope':'CPU compile only; no runtime execution or numerical claim',
    'source_sha256':{str(p):sha(p) for p in HERE.iterdir() if p.is_file()},
    'compiler_sha256':sha(Path('/usr/local/cuda/bin/nvcc')),'results':[]}
for cc in (89,120):
    output=OUT/f'elementwise_sm{cc}.o'
    command=['/usr/local/cuda/bin/nvcc','--threads=1','--expt-relaxed-constexpr','-use_fast_math','-Xcompiler=-fPIC','-rdc=false','-std=c++17',f'-arch=sm_{cc}',f'-DMPK_TARGET_CC={cc}','-DMODE_OFFLINE','-DMIRAGE_BACKEND_USE_CUDA']
    for inc in ('include','include/mirage/persistent_kernel','include/mirage/persistent_kernel/tasks/common','include/mirage/persistent_kernel/tasks/ampere'):
        command+=['-I'+str(M/inc)]
    command+=['-I'+str(HERE),'-c',str(HERE/'compile_elementwise.cu'),'-o',str(output)]
    start=time.monotonic()
    try:
        p=subprocess.run(command,capture_output=True,text=True,timeout=60,check=False)
        row={'cc':cc,'command':command,'elapsed_seconds':time.monotonic()-start,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
        if p.returncode==0:row['object_sha256']=sha(output)
    except subprocess.TimeoutExpired as e:
        row={'cc':cc,'command':command,'elapsed_seconds':time.monotonic()-start,'timeout':True,'stdout':str(e.stdout),'stderr':str(e.stderr)}
    record['results'].append(row)
    (OUT/'compile_receipt.json').write_text(json.dumps(record,indent=2)+'\n')
    if row.get('returncode')!=0:break
print(json.dumps(record,indent=2))
