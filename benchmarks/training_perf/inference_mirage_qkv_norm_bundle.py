"""CPU compile a Q/K/V dispatch around the pinned Mirage RMSNorm task."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


SOURCE=r'''
#include <cuda_runtime.h>
#include "tasks/ampere/rmsnorm.cuh"
static __device__ unsigned long long norm_hits=0;
template<int D>
__global__ void qkv_norm(void const* input,void const* qw,void const* kw,void const* ones,
                        void* output,void* snapshot,int qheads,int kvheads,float eps) {
  int row=blockIdx.x;
  void const* weight=row<qheads?qw:(row<qheads+kvheads?kw:ones);
  auto x=static_cast<type::bfloat16_t const*>(input)+row*D;
  auto y=static_cast<type::bfloat16_t*>(output)+row*D;
  if (row==0 && threadIdx.x==0) atomicAdd(&norm_hits,1ULL);
  int group=row==0?0:(row==qheads?1:(row==qheads+kvheads?2:-1));
  if (group>=0) for (int i=threadIdx.x;i<D;i+=blockDim.x)
    static_cast<type::bfloat16_t*>(snapshot)[group*D+i]=x[i];
  kernel::rms_norm_impl<type::bfloat16_t,1,D,true>(x,weight,y,eps);
}
extern "C" __attribute__((visibility("default")))
int mirage_qkv_norm(void const* x,void const* qw,void const* kw,void const* ones,
                   void* y,void* snapshot,int d,int qheads,int kvheads,float eps,void* stream) {
  if (d==256) qkv_norm<256><<<qheads+2*kvheads,128,256*6+128,static_cast<cudaStream_t>(stream)>>>(x,qw,kw,ones,y,snapshot,qheads,kvheads,eps);
  else if (d==512) qkv_norm<512><<<qheads+2*kvheads,128,512*6+128,static_cast<cudaStream_t>(stream)>>>(x,qw,kw,ones,y,snapshot,qheads,kvheads,eps);
  else return static_cast<int>(cudaErrorInvalidValue);
  return static_cast<int>(cudaGetLastError());
}
extern "C" __attribute__((visibility("default")))
int mirage_qkv_hits(unsigned long long* out,void* stream) {
  cudaError_t result=cudaMemcpyFromSymbolAsync(out,norm_hits,sizeof(*out),0,cudaMemcpyDeviceToHost,static_cast<cudaStream_t>(stream));
  if (result!=cudaSuccess) return static_cast<int>(result);
  return static_cast<int>(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}
'''


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();r=json.loads(args.runtime.read_text())
    for name,digest in r['pins'].items():
        if sha(Path(name))!=digest:raise ValueError('Pinned Mirage runtime changed: '+name)
    root=next(Path(p).parents[5] for p in r['pins'] if p.endswith('tasks/ampere/rmsnorm.cuh'))
    # Header is <root>/include/mirage/persistent_kernel/tasks/ampere/rmsnorm.cuh.
    args.output.mkdir(parents=True,exist_ok=False);source=args.output/'qkv_norm.cu';source.write_text(SOURCE)
    include=root/'include/mirage/persistent_kernel'
    command=[str(Path(r['cuda_bin'])/'nvcc'),'-std=c++17','-O3','--shared','--use_fast_math','--expt-relaxed-constexpr',
        '-DMIRAGE_BACKEND_USE_CUDA','-Xcompiler=-fPIC,-fvisibility=hidden','--threads','2',
        '-gencode=arch=compute_89,code=sm_89','-gencode=arch=compute_120,code=sm_120',
        '-I'+str(root/'include'),'-I'+str(include),'-I'+str(root/'deps/cutlass/include'),
        str(source),'-o',str(args.output/'qkv_norm.so')]
    with (args.output/'build.log').open('w') as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=120)
    (args.output/'completion.json').write_text(json.dumps(dict(completed=True,gpu_executed=False,
        source_sha256=sha(source),library_sha256=sha(args.output/'qkv_norm.so'),command=command,
        runtime_sha256=sha(args.runtime),builder_sha256=sha(Path(__file__)),
        scope='Pinned Mirage RMSNorm arithmetic retained, BF16 round before learned weight, oneCTA/head and fused3-group dispatch/counters/snapshots. Compile only; compare actual compiled native chain and FP64 before model admission.'),indent=2)+'\n')
