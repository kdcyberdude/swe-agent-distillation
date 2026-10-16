"""Prospective BF16 GELU-times-up fusion, preserving native rounding boundaries."""
import triton
import triton.language as tl
from triton.language.extra import cuda as libdevice

@triton.jit
def _kernel(G,U,D,Y,DG,DU,N:tl.constexpr,BACK:tl.constexpr,B:tl.constexpr):
    ix=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(G+ix,ix<N,0).to(tl.float32)
    up=tl.load(U+ix,ix<N,0).to(tl.float32)
    sq=x*x
    t=libdevice.libdevice.tanh(0.7978845608028654*(x+0.044715*(sq*x)))
    act=(0.5*x*(1.+t)).to(tl.bfloat16).to(tl.float32)
    if BACK:
        dm=tl.load(D+ix,ix<N,0).to(tl.float32)
        raw=(dm*up).to(tl.bfloat16).to(tl.float32)
        derivative=0.5*(1.+t)+(0.5*x)*(1.-t*t)*(0.7978845608028654*(1.+3.*0.044715*sq))
        tl.store(DG+ix,raw*derivative,ix<N)
        tl.store(DU+ix,dm*act,ix<N)
    else:
        tl.store(Y+ix,act*up,ix<N)

def apply(torch,gate,up):
    class Fused(torch.autograd.Function):
        @staticmethod
        def forward(ctx,g,u):
            ctx.save_for_backward(g,u)
            result=torch.empty_like(g)
            _kernel[(triton.cdiv(g.numel(),512),)](g,u,g,result,g,u,g.numel(),False,512,enable_fp_fusion=False)
            return result
        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx,gradient):
            g,u=ctx.saved_tensors
            dg,du=torch.empty_like(g),torch.empty_like(u)
            _kernel[(triton.cdiv(g.numel(),512),)](g,u,gradient,g,dg,du,g.numel(),True,512,enable_fp_fusion=False)
            return dg,du
    return Fused.apply(gate,up)
