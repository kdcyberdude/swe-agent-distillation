"""Export actual Mirage-generated FP8/K128 scale-preserving decode kernels."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def graph(mi,m,k,n,tile_n):
    if not 1<=m<=16 or k%128 or n%128 or tile_n not in (32,64,128):
        raise ValueError('Use the declared small decode shapes and original K128 quantization')
    g=mi.new_kernel_graph()
    x=g.new_input(dims=(m,k),dtype=mi.float8)
    w=g.new_input(dims=(k,n),strides=(1,k),dtype=mi.float8)
    a_scale=g.new_input(dims=(m,k//128),dtype=mi.float32)
    # Exact FP32 scale replication across N tiles; no new quantization.
    w_scale=g.new_input(dims=(k//128,n//tile_n),strides=(1,k//128),dtype=mi.float32)
    b=mi.new_threadblock_graph(grid_dim=(n//tile_n,1,1),block_dim=(128,1,1),
                              forloop_range=k//128,reduction_dimx=64)
    a=b.new_input(x,input_map=(-1,-1,-1),forloop_dim=1)
    weight=b.new_input(w,input_map=(1,-1,-1),forloop_dim=0)
    sa=b.new_input(a_scale,input_map=(-1,-1,-1),forloop_dim=1)
    sb=b.new_input(w_scale,input_map=(1,-1,-1),forloop_dim=0)
    product=b.mul(b.mul(b.matmul(a,weight),sa),sb)
    result=b.forloop_accum(product)
    b.new_output(result,output_map=(1,-1,-1))
    g.mark_output(g.customized([x,w,a_scale,w_scale],b)[0])
    return g


def standalone(raw):
    functions=[n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)
               and n.name.startswith('custom_kernel_')]
    if len(functions)!=1:
        raise ValueError('Require exactly one generated custom kernel')
    f=functions[0]
    return 'import triton\nimport triton.language as tl\n@triton.jit\n'+ast.get_source_segment(raw,f)+'\n',f.name


def load(directory,record):
    path=Path(directory)/record['source']
    if sha(path)!=record['source_sha256']:
        raise ValueError('Generated Mirage FP8 source changed')
    spec=importlib.util.spec_from_file_location(path.stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return getattr(module,record['function'])


def export(compiler,output):
    import torch
    import mirage as mi
    from mirage.core import generate_triton_program
    if not Path(mi.__file__).is_relative_to(compiler):
        raise ValueError('Import the isolated patched compiler, not the original runtime')
    built=json.loads((compiler/'build_completion.json').read_text())
    if sha(compiler/'python/mirage/core.cpython-312-x86_64-linux-gnu.so')!=built['extension_sha256']:
        raise ValueError('Patched compiler extension changed')
    output.mkdir(parents=True,exist_ok=False)
    records=[]
    for k,n in ((5120,34816),(17408,5120)):
        for m in (1,5,6):
            for tn in (32,64,128):
                raw=generate_triton_program(graph(mi,m,k,n,tn).cygraph,target_cc=89)['code']
                source,function=standalone(raw)
                stem=f'm{m}_k{k}_n{n}_tn{tn}'
                (output/(stem+'.mirage.py')).write_text(raw)
                (output/(stem+'.py')).write_text(source)
                records.append(dict(m=m,k=k,n=n,tile_n=tn,source=stem+'.py',function=function,
                    source_sha256=sha(output/(stem+'.py')),raw_source_sha256=sha(output/(stem+'.mirage.py')),
                    scale_repeats=128//tn,num_warps=4,num_stages=2,
                    output_contract='FP32 K128 accumulation and original scales; final BF16 destination store, matching native vLLM.'))
    if torch.cuda.is_initialized():
        raise ValueError('CPU export must not initialize CUDA')
    (output/'manifest.json').write_text(json.dumps(dict(completed=True,gpu_executed=False,
        compiler=str(compiler),compiler_completion_sha256=sha(compiler/'build_completion.json'),
        source_sha256=sha(Path(__file__)),records=records),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    export(args.compiler,args.output)
