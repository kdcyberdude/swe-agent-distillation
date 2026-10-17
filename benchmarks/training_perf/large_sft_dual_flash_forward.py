"""Unqualified forward-only online attention with dual BF16 value contractions.

Independent pointer-load implementation of the online algorithm described by
Triton's fused-attention tutorial (OpenAI kernel team; MIT attribution below).
No TMA, warp specialization, autotune, framework import or CUDA access on load.
This is neither native-byte arithmetic nor an exact match to native backward.
"""
from functools import lru_cache
import linecache
from pathlib import Path
from types import ModuleType, SimpleNamespace

LENGTHS = (32078, 32101, 32140, 32142, 32157, 32212, 32768)
BLOCK_M, LOCAL_BLOCK_N, GLOBAL_BLOCK_N, NUM_WARPS = 32, 64, 32, 8
PRIMARY_SOURCE = dict(
    commit='dc3101b3a6fe03f20fa7384c4d312ee17f160415',
    tutorial_url='https://raw.githubusercontent.com/triton-lang/triton/dc3101b3a6fe03f20fa7384c4d312ee17f160415/python/tutorials/06-fused-attention.py',
    tutorial_sha256='36eb1f04b8ae795a554c69529e8c930edc5727a43322b39e87f916c535d7ba63',
    license_url='https://raw.githubusercontent.com/triton-lang/triton/dc3101b3a6fe03f20fa7384c4d312ee17f160415/LICENSE',
    license_sha256='92640fb97222fd0a698ff28ce0c3782c172623f8d6c609b557636a80f28fb946',
    attribution='Triton fused-attention tutorial, OpenAI kernel team; independent adaptation',
    license='MIT')

KERNEL_SOURCE = '''@triton.jit
def _kernel(Q,K,V,O,T,QH:tl.constexpr,QT:tl.constexpr,QD:tl.constexpr,
            KH:tl.constexpr,KT:tl.constexpr,KD:tl.constexpr,
            VH:tl.constexpr,VT:tl.constexpr,VD:tl.constexpr,
            OT:tl.constexpr,OH:tl.constexpr,OD:tl.constexpr,
            D:tl.constexpr,G:tl.constexpr,W:tl.constexpr,
            M:tl.constexpr,N:tl.constexpr):
    block=tl.program_id(0);head=tl.program_id(1);kvhead=head//G
    rows=block*M+tl.arange(0,M)
    dims=tl.arange(0,D)
    lanes=tl.arange(0,N)
    query=tl.load(Q+head*QH+rows[:,None]*QT+dims[None,:]*QD,
                  rows[:,None]<T,other=0)
    maximum=tl.full((M,),-float("inf"),tl.float32)
    denominator=tl.zeros((M,),tl.float32)
    numerator=tl.zeros((M,D),tl.float32)
    first=0
    if W>0:
        first=(tl.maximum(0,block*M-W+1)//N)*N
    last=tl.minimum(T,(block+1)*M)
    for start in range(first,last,N):
        columns=start+lanes
        key=tl.load(K+kvhead*KH+dims[:,None]*KD+columns[None,:]*KT,
                    columns[None,:]<T,other=0)
        scores=tl.dot(query,key,input_precision="ieee",out_dtype=tl.float32)
        legal=(rows[:,None]<T)&(columns[None,:]<T)&(columns[None,:]<=rows[:,None])
        if W>0:
            legal=legal&(columns[None,:]>rows[:,None]-W)
        scores=tl.where(legal,scores*1.4426950408889634,-float("inf"))
        new_maximum=tl.maximum(maximum,tl.max(scores,1))
        # An aligned first local key tile can be wholly masked for later rows.
        # Keep zero mass until those rows encounter their first legal key.
        safe_maximum=tl.where(new_maximum==-float("inf"),0.0,new_maximum)
        alpha=tl.where(maximum==-float("inf"),0.0,tl.exp2(maximum-safe_maximum))
        weights=tl.exp2(scores-safe_maximum[:,None])
        high=weights.to(tl.bfloat16,fp_downcast_rounding="rtne")
        residual=tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;","=f,f,f",
            [weights,high.to(tl.float32)],dtype=tl.float32,is_pure=True,pack=1)
        low=residual.to(tl.bfloat16,fp_downcast_rounding="rtne")
        value=tl.load(V+kvhead*VH+columns[:,None]*VT+dims[None,:]*VD,
                      columns[:,None]<T,other=0)
        numerator=numerator*alpha[:,None]
        numerator=tl.dot(high,value,numerator,input_precision="ieee",out_dtype=tl.float32)
        numerator=tl.dot(low,value,numerator,input_precision="ieee",out_dtype=tl.float32)
        denominator=denominator*alpha+tl.sum(weights,1)
        maximum=new_maximum
    divisor=tl.where(rows<T,denominator,1.0)
    result=(numerator/divisor[:,None]).to(tl.bfloat16,fp_downcast_rounding="rtne")
    tl.store(O+rows[:,None]*OT+head*OH+dims[None,:]*OD,result,rows[:,None]<T)
'''


def block_n(window):
    return GLOBAL_BLOCK_N if window is None else LOCAL_BLOCK_N


def key_tiles(length, query_start, window):
    if not 1 <= length <= 32768 or query_start % BLOCK_M or not 0 <= query_start < length or window not in (None, 1024):
        raise ValueError('Exact bounded local/global query geometry required')
    width = block_n(window)
    first = 0 if window is None else max(0, query_start-window+1)//width*width
    return range(first, min(length, query_start+BLOCK_M), width)


def allowed(query, key, length, window):
    return 0 <= key <= query < length and (window is None or key > query-window)


@lru_cache(maxsize=1)
def bind_kernel():
    import triton
    import triton.language as tl
    if triton.__version__ != '3.7.1':
        raise ValueError('Pinned Triton3.7.1 required')
    name = str(Path(__file__).resolve()) + ':dual_online_forward'
    linecache.cache[name] = (len(KERNEL_SOURCE), None, KERNEL_SOURCE.splitlines(True), name)
    module = ModuleType('dual_online_forward_kernel')
    module.__file__ = name
    module.__dict__.update(triton=triton, tl=tl)
    exec(compile(KERNEL_SOURCE, name, 'exec'), module.__dict__)
    return module._kernel


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit dual-online forward admission required')
    try:
        from . import large_sft_attention as validation
        from . import large_sft_batched_attention as lifecycle
    except ImportError:
        import large_sft_attention as validation
        import large_sft_batched_attention as lifecycle
    validator = validation.create(torch, enabled=True)
    ledger = dict(local_forward=0, global_forward=0, kernel_launches=0)

    def forward(q, k, v, window):
        length, dimension, groups = validator.validate(q, k, v, window=window)
        with lifecycle._empty_fill(torch, validator.flags), torch.no_grad():
            out = torch.empty((1, length, 32, dimension), device=q.device, dtype=q.dtype)
            bind_kernel()[((length+BLOCK_M-1)//BLOCK_M, 32)](
                q, k, v, out, length, *q.stride()[1:], *k.stride()[1:], *v.stride()[1:],
                *out.stride()[1:], D=dimension, G=groups, W=0 if window is None else window,
                M=BLOCK_M, N=block_n(window), num_warps=NUM_WARPS, num_stages=1,
                enable_fp_fusion=False, enable_reflect_ftz=False)
        ledger['local_forward' if window is not None else 'global_forward'] += 1
        ledger['kernel_launches'] += 1
        return out

    return SimpleNamespace(forward=forward, validate=validator.validate, flags=validator.flags,
        ledger=ledger, forward_only=True, numerical_qualified=False,
        training_integration_ready=False, performance_qualified=False,
        primary_source=PRIMARY_SOURCE, intended_architectures=('SM89','SM120'),
        architecture_compile_verified=False,
        candidate_arithmetic="FP32 online max/denominator/numerator; dual BF16 unnormalized exp weights; high then residual dot accumulation; no native-byte equivalence")


# Upstream attribution and permission notice retained for the tutorial algorithm.
LICENSE_NOTICE = '/*\n* Copyright 2018-2020 Philippe Tillet\n* Copyright 2020-2022 OpenAI\n*\n* Permission is hereby granted, free of charge, to any person obtaining\n* a copy of this software and associated documentation files\n* (the "Software"), to deal in the Software without restriction,\n* including without limitation the rights to use, copy, modify, merge,\n* publish, distribute, sublicense, and/or sell copies of the Software,\n* and to permit persons to whom the Software is furnished to do so,\n* subject to the following conditions:\n*\n* The above copyright notice and this permission notice shall be\n* included in all copies or substantial portions of the Software.\n*\n* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,\n* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF\n* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.\n* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY\n* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,\n* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE\n* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.\n*/\n'
