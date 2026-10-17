"""Compile an isolated Mirage unary-chain extension preserving BF16 softcap rounds."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import subprocess


SOURCE=r'''
#include <cuda_runtime.h>
#include "element_unary.cuh"
static __device__ unsigned long long softcap_hits=0;
template<bool RECIPROCAL>
__global__ void softcap(void const* input,void* output,void* snapshot,int count) {
  using T=type::bfloat16_t;
  using OP=kernel::ElementUnaryOpType;
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i==0) atomicAdd(&softcap_hits,1ULL);
  if (i<count) {
    T value=static_cast<T const*>(input)[i];
    float scalar[3]={RECIPROCAL?1.0f/30.0f:30.0f,0.0f,30.0f};
    T result;
    if constexpr (RECIPROCAL)
      result=kernel::perform_element_unary_chain<T,OP::MULSCALAR,OP::TANH,OP::MULSCALAR>(value,scalar,0);
    else
      result=kernel::perform_element_unary_chain<T,OP::DIVSCALAR,OP::TANH,OP::MULSCALAR>(value,scalar,0);
    static_cast<T*>(output)[i]=result;
    if (i<262144) static_cast<T*>(snapshot)[i]=value;
  }
}
extern "C" __attribute__((visibility("default")))
int mirage_softcap(void const* x,void* y,void* snapshot,int count,int reciprocal,void* stream) {
  if (reciprocal) softcap<true><<<(count+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>(x,y,snapshot,count);
  else softcap<false><<<(count+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>(x,y,snapshot,count);
  return static_cast<int>(cudaGetLastError());
}
extern "C" __attribute__((visibility("default")))
int mirage_softcap_hits(unsigned long long* out,void* stream) {
  auto result=cudaMemcpyFromSymbolAsync(out,softcap_hits,sizeof(*out),0,cudaMemcpyDeviceToHost,static_cast<cudaStream_t>(stream));
  if (result!=cudaSuccess) return static_cast<int>(result);
  return static_cast<int>(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}
'''


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def patched(source):
    old='  ADDSCALAR\n';assert source.count(old)==1
    source=source.replace(old,'  ADDSCALAR,\n  DIVSCALAR,\n  TANH\n')
    old='''  } else if constexpr (OP == ElementUnaryOpType::ADDSCALAR) {
    return bfloat16(scalar + float(a));
''';assert source.count(old)==1
    return source.replace(old,old+'''  } else if constexpr (OP == ElementUnaryOpType::DIVSCALAR) {
    return bfloat16(float(a) / scalar);
  } else if constexpr (OP == ElementUnaryOpType::TANH) {
    return bfloat16(tanhf(float(a)));
''')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();runtime=json.loads(args.runtime.read_text())
    for name,digest in runtime['pins'].items():
        if sha(Path(name))!=digest:raise ValueError('Pinned original Mirage runtime changed')
    root=next(Path(p).parents[5] for p in runtime['pins'] if p.endswith('tasks/ampere/rmsnorm.cuh'))
    header=root/'include/mirage/persistent_kernel/tasks/ampere/element_unary.cuh';original=header.read_text();changed=patched(original)
    args.output.mkdir(parents=True,exist_ok=False);(args.output/'element_unary.cuh').write_text(changed)
    patch=''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),fromfile='a/element_unary.cuh',tofile='b/element_unary.cuh'))
    (args.output/'mirage_softcap.patch').write_text(patch);source=args.output/'softcap.cu';source.write_text(SOURCE)
    command=[str(Path(runtime['cuda_bin'])/'nvcc'),'-std=c++17','-O3','--shared','--expt-relaxed-constexpr',
        '-DMIRAGE_BACKEND_USE_CUDA','-Xcompiler=-fPIC,-fvisibility=hidden','--threads','2',
        '-gencode=arch=compute_89,code=sm_89','-gencode=arch=compute_120,code=sm_120',
        '-I'+str(args.output.resolve()),'-I'+str(root/'include'),'-I'+str(root/'include/mirage/persistent_kernel'),
        '-I'+str(root/'deps/cutlass/include'),str(source),'-o',str(args.output/'softcap.so')]
    with (args.output/'build.log').open('w') as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=120)
    (args.output/'completion.json').write_text(json.dumps(dict(completed=True,GPU_executed=False,command=command,
        source_sha256=sha(source),original_header=str(header),original_header_sha256=sha(header),
        header_sha256=sha(args.output/'element_unary.cuh'),library_sha256=sha(args.output/'softcap.so'),
        patch_sha256=sha(args.output/'mirage_softcap.patch'),builder_sha256=sha(Path(__file__)),
        scope='Actual Mirage unary-chain task extended with DIVSCALAR/TANH, retaining BF16 round after each operation. Original checkout unchanged. Both direct division and reciprocal multiplication compiled; neither qualified until exhaustive native BF16-domain/FP64/stream/replay and unchanged1.1cold checks. Fused full-first-row snapshot and launch counter overhead included.'),indent=2)+'\n')
