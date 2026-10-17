"""Export Mirage's experimental B1 BF16 GEMV with explicit FP32 tree sums."""
import argparse
import json
from pathlib import Path

from inference_mirage_fp8_graph import standalone,sha


FAMILIES=(('31b_head_tp2',5376,32768,131072),('qwen_mtp_fc',10240,5120,5120),
          ('qwen_head',5120,24832,248320))


def graph(mi,k,n,tile_n):
    if k%128 or n%tile_n or n//tile_n>4096:
        raise ValueError('Use exact full-K128 loops and bounded output-column tiles')
    g=mi.new_kernel_graph()
    x=g.new_input(dims=(1,k),dtype=mi.bfloat16)
    w=g.new_input(dims=(k,n),strides=(1,k),dtype=mi.bfloat16)
    b=mi.new_threadblock_graph(grid_dim=(n//tile_n,1,1),block_dim=(128,1,1),
                              forloop_range=k//128,reduction_dimx=64)
    a=b.new_input(x,input_map=(-1,-1,-1),forloop_dim=1)
    weight=b.new_input(w,input_map=(1,-1,-1),forloop_dim=0)
    result=b.forloop_accum(b.matmul(a,weight))
    b.new_output(result,output_map=(1,-1,-1))
    g.mark_output(g.customized([x,w],b)[0])
    return g


def export(compiler,output):
    import torch,mirage as mi
    from mirage.core import generate_triton_program
    built=json.loads((compiler/'build_completion.json').read_text())
    if (not Path(mi.__file__).is_relative_to(compiler) or
        sha(compiler/'python/mirage/core.cpython-312-x86_64-linux-gnu.so')!=built['extension_sha256']):
        raise ValueError('Use the isolated experimental GEMV compiler')
    output.mkdir(parents=True,exist_ok=False);records=[]
    for family,k,n,full_n in FAMILIES:
        for tn in (8,16,32,64,128,256):
            raw=generate_triton_program(graph(mi,k,n,tn).cygraph,target_cc=120)['code']
            source,function=standalone(raw)
            if 'tl.dot(' in source or 'tl.sum(tl.trans(' not in source:
                raise ValueError('Expected the declared FP32 SIMT GEMV lowering')
            stem=f'{family}_tn{tn}'
            (output/(stem+'.mirage.py')).write_text(raw);(output/(stem+'.py')).write_text(source)
            records.append(dict(family=family,k=k,partition_n=n,output_n=full_n,tile_n=tn,
                source=stem+'.py',function=function,source_sha256=sha(output/(stem+'.py')),
                raw_source_sha256=sha(output/(stem+'.mirage.py')),num_warps=4,num_stages=2))
    if torch.cuda.is_initialized():raise ValueError('CPU export must not initialize CUDA')
    (output/'manifest.json').write_text(json.dumps(dict(completed=True,gpu_executed=False,
        compiler=str(compiler),compiler_completion_sha256=sha(compiler/'build_completion.json'),
        source_sha256=sha(Path(__file__)),records=records,
        scope='Original BF16 matrices only; FP32 products/tree partials alter reduction order. Numerical, speed, actual-input and full model-quality gates remain required.'),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--compiler',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();export(args.compiler,args.output)
