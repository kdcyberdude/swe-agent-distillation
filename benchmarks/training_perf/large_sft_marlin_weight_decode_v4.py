"""Read eight native Marlin tiles per64x128 exact-BF16 output block."""
import ast
import inspect
from pathlib import Path

import triton
import triton.language as tl

try:
    from . import large_sft_marlin_weight_decode_v3 as parent
except ImportError:
    import large_sft_marlin_weight_decode_v3 as parent

TILE_AXES=(8,9,11,3,4,5,0,1,2,12,6,7,10)
tables=parent.tables


@triton.jit
def _decode(Q,S,SP,W,K:tl.constexpr,GROUP_N:tl.constexpr,OFFSET:tl.constexpr):
    first_n=tl.program_id(0)*64+OFFSET;first_k=tl.program_id(1)*128
    base=tl.program_id(1)*8*(GROUP_N*2)+(first_n//64)*128
    packed=tl.load(Q+base+tl.arange(0,8)[:,None]*(GROUP_N*2)+tl.arange(0,128)[None,:])
    bits=(packed[:,:,None]>>(tl.arange(0,8)[None,None,:]*4))&15
    bits=tl.reshape(bits,(2,2,2,2,2,2,2,2,2,2,2,2,2))
    signed=tl.reshape(tl.permute(bits,(8,9,11,3,4,5,0,1,2,12,6,7,10)),(64,128))-8
    n=first_n+tl.arange(0,64);k=first_k+tl.arange(0,128)
    scale_rows=first_n+tl.load(SP+tl.arange(0,64))
    groups=tl.program_id(1)*4+tl.arange(0,4)
    scales=tl.load(S+groups[None,:]*GROUP_N+scale_rows[:,None]).to(tl.float32)
    scales=tl.reshape(tl.broadcast_to(scales[:,:,None],(64,4,32)),(64,128))
    value=tl.cast(signed.to(tl.float32)*scales,tl.bfloat16,fp_downcast_rounding='rtne')
    tl.store(W+(n-OFFSET)[:,None]*K+k[None,:],value)


SEAMS=[('k%32==0','k%128==0'),('_decode[(n//64,k//32)]','_decode[(n//64,k//128)]')]


def source():
    original=inspect.getsource(parent.decode);changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


namespace={**vars(parent),'_decode':_decode}
exec(compile(source(),__file__+':same_format_guards_larger_K_tile','exec'),namespace)
decode=namespace['decode']


def geometry():
    import numpy as np
    import torch
    path=Path(__file__).parents[1]/'.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/marlin_utils_test.py'
    tree=ast.parse(path.read_text());names={'get_weight_perm','marlin_permute_weights'}
    scope=dict(torch=torch,np=np,GPTQ_MARLIN_TILE=16)
    exec(compile(ast.Module(body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names],type_ignores=[]),str(path),'exec'),scope)
    expected=torch.arange(512*384).reshape(512,384)
    packed=scope['marlin_permute_weights'](expected.T.contiguous(),384,512,scope['get_weight_perm'](4,False)).flatten()
    checks=0
    for n in range(0,512,64):
        for k in range(0,384,128):
            base=(k//128)*8*(512*2)+(n//64)*128
            tile=torch.cat([packed[(base+i*512*2)*8:(base+i*512*2)*8+1024] for i in range(8)])
            restored=tile.reshape(*([2]*13)).permute(TILE_AXES).reshape(64,128)
            assert torch.equal(restored,expected[n:n+64,k:k+128]);checks+=1
    kernel=next(node for node in ast.parse(Path(__file__).read_text()).body if isinstance(node,ast.FunctionDef) and node.name=='_decode')
    axes=[ast.literal_eval(node.args[1]) for node in ast.walk(kernel) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='permute']
    assert axes==[TILE_AXES]
    return dict(all_v4_tile_coordinates_exact=True,tiles=checks,coordinates=512*384,
        grouped_N_and_K_offsets_exact=True,GPU_stage_or_model_admitted=False,primary_reference=str(path))
