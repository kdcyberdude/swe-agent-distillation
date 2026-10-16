"""Experimental half products with fused BF16 boundaries and native MLP VJP rounding."""
import importlib.util
from pathlib import Path
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
spec=importlib.util.spec_from_file_location('half_epilogue_base',Path(__file__).with_name('small_sft50_half_cached_owned.py'))
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)

@triton.jit
def _gate(G,U,D,Y,DG,DU,N:tl.constexpr,BACK:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(G+i,i<N,0).to(tl.bfloat16).to(tl.float32)
    u=tl.load(U+i,i<N,0).to(tl.bfloat16).to(tl.float32)
    sq=x*x;t=libdevice.tanh(0.7978845608028654*(x+0.044715*sq*x))
    act=(0.5*x*(1.+t)).to(tl.bfloat16).to(tl.float32)
    if BACK:
        dm=(tl.load(D+i,i<N,0).to(tl.float32)/1024.).to(tl.bfloat16).to(tl.float32)
        raw=(dm*u).to(tl.bfloat16).to(tl.float32)
        derivative=0.5*(1.+t)+(0.5*x)*(1.-t*t)*(0.7978845608028654*(1.+3.*0.044715*sq))
        dg=(raw*derivative).to(tl.bfloat16).to(tl.float32)
        du=(dm*act).to(tl.bfloat16).to(tl.float32)
        tl.store(DG+i,(dg*1024.).to(tl.float16),i<N)
        tl.store(DU+i,(du*1024.).to(tl.float16),i<N)
    else:tl.store(Y+i,(act*u).to(tl.bfloat16),i<N)

@triton.jit
def _sum(A,B,Y,N:tl.constexpr,T:tl.constexpr):
    i=tl.program_id(0)*T+tl.arange(0,T)
    a=(tl.load(A+i,i<N,0).to(tl.float32)/1024.).to(tl.bfloat16).to(tl.float32)
    b=(tl.load(B+i,i<N,0).to(tl.float32)/1024.).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+i,(a+b).to(tl.bfloat16),i<N)

def product(torch,inputs,weight,*,gradient=False,converted=False):
    if converted:x=inputs
    else:
        assert inputs.dtype==torch.bfloat16 and inputs.is_contiguous()
        x=torch.empty_like(inputs,dtype=torch.float16)
        base.parent.kernels()[1][(triton.cdiv(x.numel(),2048),)](inputs,x,1024. if gradient else 1.,x.numel(),2048,num_warps=4)
    before=torch.backends.cuda.matmul.allow_fp16_accumulation
    try:
        torch.backends.cuda.matmul.allow_fp16_accumulation=True
        return torch.nn.functional.linear(x,base.parent.converted(weight))
    finally:torch.backends.cuda.matmul.allow_fp16_accumulation=before

def finish(torch,result):
    out=torch.empty_like(result,dtype=torch.bfloat16)
    base.finishing()[(triton.cdiv(out.numel(),2048),)](result,out,1.,out.numel(),2048,num_warps=4)
    return out

def middle(torch,gate,up):
    out=torch.empty_like(gate,dtype=torch.bfloat16)
    _gate[(triton.cdiv(out.numel(),512),)](gate,up,gate,out,gate,up,out.numel(),False,512,enable_fp_fusion=False)
    return out

def input_vjp(torch,x,g,wg,wu,wd):
    gate,up=product(torch,x,wg),product(torch,x,wu)
    dm=product(torch,g,wd.T,gradient=True)
    dg,du=torch.empty_like(gate),torch.empty_like(up)
    _gate[(triton.cdiv(gate.numel(),512),)](gate,up,dm,gate,dg,du,gate.numel(),True,512,enable_fp_fusion=False)
    dxg=product(torch,dg,wg.T,converted=True);dxu=product(torch,du,wu.T,converted=True)
    out=torch.empty_like(dxg,dtype=torch.bfloat16)
    _sum[(triton.cdiv(out.numel(),512),)](dxg,dxu,out,out.numel(),512,enable_fp_fusion=False)
    return out

def forward(torch,x,wg,wu,wd):
    return finish(torch,product(torch,middle(torch,product(torch,x,wg),product(torch,x,wu)),wd))
