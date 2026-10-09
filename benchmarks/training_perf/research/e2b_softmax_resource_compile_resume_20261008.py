"""Default-off CPU-only explicit SM120 compilation of the row-scheduling clone."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import re
import signal
import subprocess
import time

HERE=Path(__file__).resolve().parent


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0}');return
    began=time.monotonic();plan=json.loads(args.plan.read_text())
    def alarm(signum,frame):raise TimeoutError('Original180s CPU compilation bound exceeded')
    signal.signal(signal.SIGALRM,alarm);signal.setitimer(signal.ITIMER_REAL,180)
    if plan['CPU_compile_admitted'] is not True:raise ValueError('Explicit root CPU compile admission required')
    if len(os.sched_getaffinity(0))!=2:raise ValueError('Inherit exactly two root-assigned compile cores')
    resource.setrlimit(resource.RLIMIT_AS,(6*2**30,6*2**30));os.environ.update(CUDA_VISIBLE_DEVICES='',TORCH_CUDA_ARCH_LIST='12.0',MAX_JOBS='1',CUDA_HOME='/usr/local/cuda-13',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    for path,digest in plan['source_sha256'].items():
        if sha(path)!=digest:raise ValueError('Immutable compile source changed: '+path)
    import torch
    from torch.utils.cpp_extension import load
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if torch.cuda.is_initialized():raise ValueError('CPU compiler must not create a CUDA context')
    args.output.mkdir(exist_ok=False)
    module=load(name='e2b_softmax_resource_head_interleave_resume_20261008',sources=[str(HERE/'e2b_softmax_resource_head_interleave_resume_20261008.cu')],
        extra_cuda_cflags=['-O3','-lineinfo'],extra_cflags=['-O2'],build_directory=str(args.output),verbose=True)
    if torch.cuda.is_initialized():raise ValueError('Compilation created CUDA context')
    dump=subprocess.run(['/usr/local/cuda-13/bin/cuobjdump','--dump-resource-usage',module.__file__],capture_output=True,text=True,check=True,timeout=10).stdout
    resource_path=args.output/'cuobjdump-resource-usage.txt';resource_path.write_text(dump)
    if set(re.findall(r'arch = (sm_\d+)',dump))!={'sm_120'}:raise ValueError('Explicit SM120 only binary required')
    kernels={}
    for name in ('fused_forward','recompute_vjp'):
        match=re.search(r'Function [^\n]*'+name+r'[^\n]*:\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',dump)
        if match is None:raise ValueError('Missing targeted compiled kernel resources')
        kernels[name]=dict(zip(('registers','stack_bytes','static_shared_bytes','local_bytes'),map(int,match.groups())))
        if kernels[name]['registers']>64 or kernels[name]['stack_bytes'] or kernels[name]['local_bytes']:raise ValueError('Candidate loses one-block/no-spill resource admission')
    result=dict(schema='e2b_softmax_resource_compile_receipt_v1',status='CPU_SM120_COMPILE_COMPLETED',plan_sha256=sha(args.plan),
        compiled_library=dict(path=str(Path(module.__file__).resolve()),sha256=sha(module.__file__)),source_sha256=plan['source_sha256'],
        CUDA_arch_list='12.0',NVCC_math_flags=['-O3','-lineinfo'],compiled_kernel_resources=kernels,resource_dump=dict(path=str(resource_path.resolve()),sha256=sha(resource_path)),CPU_affinity=sorted(os.sched_getaffinity(0)),GPU_calls=0,CUDA_context_initialized=False,
        wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    if result['wall_seconds']>180 or result['peak_RSS_bytes']>6*2**30:raise ValueError('Bounded CPU compilation exceeded')
    with (args.output/'compile-receipt.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':main()
