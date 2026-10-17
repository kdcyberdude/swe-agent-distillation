"""Export pinned Mirage BF16 projections as standalone, counted CUDA libraries.

Generation and NVCC compilation are CPU-only. GPU numerical/performance gates
are separate. The generated matrix arithmetic is retained byte-for-byte;
instrumentation copies its real input and counts actual device executions.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import site
import subprocess
import sys


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def instrument(source, k):
    pattern=r'__global__\s+void\s+__launch_bounds__\([^)]*\)\s+(\w+)\(([^{}]*)\)\s*\{'
    matches=list(re.finditer(pattern,source))
    if len(matches)!=1:
        raise ValueError('A projection must contain exactly one generated CUDA kernel')
    match=matches[0]
    name,signature=match.groups()
    inputs=re.findall(r'bfloat16_t\s+const\s*\*\s*__restrict__\s+(\w+)',signature)
    if len(inputs)!=2:
        raise ValueError('Require the generated BF16 input/weight signature')
    replacement=match.group(0).replace(signature,signature+', bfloat16_t* __restrict__ mirage_last_input')
    replacement+='\n  if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0) {\n'
    replacement+='    if (threadIdx.x==0) atomicAdd(&mirage_hits, 1ULL);\n'
    replacement+=f'    if (mirage_last_input) for (int i=threadIdx.x;i<{k};i+=blockDim.x) mirage_last_input[i]={inputs[0]}[i];\n  }}\n'
    output=source[:match.start()]+'static __device__ unsigned long long mirage_hits=0;\n'+replacement+source[match.end():]
    call=rf'({re.escape(name)}<<<[^;]+?>>>\()([^;]*)(\);)'
    output,count=re.subn(call,lambda m:m[1]+m[2]+', (bfloat16_t*)buf'+m[3],output)
    if count!=1:
        raise ValueError('Require exactly one generated launch site')
    return output+r'''

extern "C" __attribute__((visibility("default")))
int mirage_launch(void const* x, void const* weight, void* y, void* last_input, cudaStream_t stream) {
  execute_mugraph({x,weight},{y},last_input,stream,nullptr);
  return static_cast<int>(cudaGetLastError());
}

extern "C" __attribute__((visibility("default")))
int mirage_read_hits(unsigned long long* out, cudaStream_t stream) {
  cudaError_t result=cudaMemcpyFromSymbolAsync(out,mirage_hits,sizeof(*out),0,cudaMemcpyDeviceToHost,stream);
  if (result!=cudaSuccess) return static_cast<int>(result);
  return static_cast<int>(cudaStreamSynchronize(stream));
}
'''


def build(spec, output):
    runtime=json.loads(Path(spec['mirage_runtime']).read_text())
    for name,digest in runtime['pins'].items():
        if sha(Path(name))!=digest:
            raise ValueError('Pinned Mirage runtime changed: '+name)
    # Reuse baseline Torch, then add only the already-pinned Mirage dependencies.
    import torch
    os.environ['PATH']=runtime['cuda_bin']+os.pathsep+os.environ['PATH']
    sys.path[:0]=runtime['torch_site'].split(os.pathsep)
    site.addsitedir(runtime['torch_site'].split(os.pathsep)[0])
    import mirage as mi
    from mirage.core import generate_cuda_program
    from mirage.kernel import get_key_paths
    from mirage_projection_tune import projection
    _,include,deps=get_key_paths()
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for geometry in spec['geometries']:
        k,n,tn,tk,target=(geometry[key] for key in ('k','partition_n','tile_n','tile_k','target'))
        if k%tk or n%tn or n//tn>4096 or target not in (89,120):
            raise ValueError('Require exact K/N tiling within the Mirage grid limit')
        graph=projection(mi,k,n,tn,tk)
        generated=generate_cuda_program(graph.cygraph,target_cc=89 if target==120 else target,
            input_strides=[(k,1),(1,k)],num_warp_groups=2,pipeline_stages=2,
            profiling=False,enable_online_softmax=False)
        if generated['buf_size'] or generated['profiler_buf_size'] or 'F32BF16BF16F32' not in generated['code']:
            raise ValueError('Require a direct BF16/FP32-accumulating matrix projection')
        if generated['max_smem_size']>99*1024:
            raise ValueError('Kernel exceeds the supported per-block shared memory')
        stem=f'k{k}_n{n}_tn{tn}_tk{tk}_sm{target}'
        raw,source,library=(output/(stem+suffix) for suffix in ('.mirage.cu','.cu','.so'))
        raw.write_text(generated['code'])
        source.write_text(instrument(generated['code'],k))
        command=[str(Path(runtime['cuda_bin'])/'nvcc'),'-std=c++17','-O3','--shared',
            '--expt-relaxed-constexpr','--use_fast_math','-DMIRAGE_BACKEND_USE_CUDA',
            '--threads','2','-Xcompiler=-fPIC,-fvisibility=hidden',
            f'-gencode=arch=compute_{target},code=sm_{target}',
            '-I'+str(Path(include)/'mirage/transpiler/runtime'),'-I'+str(Path(deps)/'cutlass/include'),
            '-I'+str(Path(deps)/'cutlass/tools/util/include'),str(source),'-lcublas','-o',str(library)]
        with (output/(stem+'.build.log')).open('w') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=180,check=True)
        row=geometry | dict(library=library.name,library_sha256=sha(library),
            generated_source=raw.name,generated_source_sha256=sha(raw),
            source=source.name,source_sha256=sha(source),shared_bytes=generated['max_smem_size'],
            output_directives=generated['output_directives'],compile_command=command)
        rows.append(row)
        (output/'libraries.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(json.dumps(dict(compiled=stem,shared_bytes=row['shared_bytes'])),flush=True)
    (output/'completion.json').write_text(json.dumps(dict(completed=True,gpu_executed=False,
        source_sha256=sha(Path(__file__)),spec=spec,runtime=runtime,libraries=rows,
        torch_version=torch.__version__,scope='Actual pinned Mirage code generation and CPU NVCC only; no GPU correctness, speed or model quality claim.'),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    build(json.loads(args.spec.read_text()),args.output)
