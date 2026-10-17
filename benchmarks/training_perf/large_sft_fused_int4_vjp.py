"""Launch screen for original-axis int4/BF16-scale input VJP.

Use the retained prototype's unmodified arithmetic: decode each represented
weight to BF16 before its FP32-accumulating BF16 dot. The transposed use of
the original group32 quantization stays intact, with no requantization.
Only launch tile/warp/stage choices vary; numerical/model gates remain separate.
"""
import ast
from functools import lru_cache
import linecache
from pathlib import Path
from types import ModuleType

ORIGINAL=Path(__file__).parent/'research/sft31_w4_input_vjp_v1.py'
CONFIGURATIONS=((32,64,64,4,3),(64,64,64,4,3),(64,128,64,4,3),
    (128,64,64,8,3),(128,128,64,8,2),(64,128,128,8,1))


def source():
    original=ORIGINAL.read_text();tree=ast.parse(original)
    node=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='_input_vjp')
    assert len(node.decorator_list)==1 and ast.unparse(node.decorator_list[0])=='triton.jit'
    return ''.join(original.splitlines(True)[node.decorator_list[0].lineno-1:node.end_lineno])


@lru_cache(maxsize=1)
def kernel():
    import triton
    import triton.language as tl
    assert triton.__version__=='3.7.1'
    rendered=source();filename=str(Path(__file__).resolve())+':original_decode_then_dot'
    linecache.cache[filename]=(len(rendered),None,rendered.splitlines(True),filename)
    module=ModuleType('large_sft_original_int4_input_vjp');module.__file__=filename
    module.__dict__.update(triton=triton,tl=tl)
    exec(compile(rendered,filename,'exec'),module.__dict__)
    return module._input_vjp


def matmul(torch,incoming,packed,scales,configuration):
    assert configuration in CONFIGURATIONS
    assert incoming.ndim==2 and incoming.dtype==scales.dtype==torch.bfloat16 and packed.dtype==torch.int32
    assert incoming.is_cuda and incoming.device==packed.device==scales.device
    assert incoming.is_contiguous() and packed.is_contiguous() and scales.is_contiguous()
    m,n=incoming.shape;k=packed.shape[1]*8
    assert packed.shape[0]==n and tuple(scales.shape)==(n,k//32) and n%32==k%32==0
    bm,bk,bn,warps,stages=configuration
    output=torch.empty((m,k),device=incoming.device,dtype=incoming.dtype)
    kernel()[((m+bm-1)//bm,(k+bk-1)//bk)](incoming,packed,scales,output,m,n,k,bm,bk,bn,
        num_warps=warps,num_stages=stages,enable_fp_fusion=False,enable_reflect_ftz=False)
    return output
