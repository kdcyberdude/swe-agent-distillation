"""Fused storage-only INT8 reconstruction codec; original GEMM precision retained."""
from functools import lru_cache
import math

SOURCE = '''@triton.jit
def pack(X,Q,S,N:tl.constexpr):
    group=tl.program_id(0)
    index=group*256+tl.arange(0,256)
    x=tl.load(X+index,index<N,other=0).to(tl.float32)
    maximum=tl.max(tl.abs(x),0)
    scale=tl.where(maximum>0,tl.div_rn(maximum,127.),1.)
    value=libdevice.rint(tl.div_rn(x,scale))
    value=tl.minimum(tl.maximum(value,-127.),127.)
    tl.store(Q+index,value.to(tl.int8))
    tl.store(S+group,scale)

@triton.jit
def unpack(Q,S,Y,N:tl.constexpr):
    index=tl.program_id(0)*1024+tl.arange(0,1024)
    q=tl.load(Q+index,index<N,other=0).to(tl.float32)
    scale=tl.load(S+index//256,index<N,other=1.)
    tl.store(Y+index,q*scale,index<N)
'''


@lru_cache(maxsize=1)
def kernels():
    import linecache
    from types import ModuleType
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
    name = __file__ + ':codec'
    linecache.cache[name] = (len(SOURCE), None, SOURCE.splitlines(True), name)
    module = ModuleType('small_sft_int8_codec')
    module.__dict__.update(triton=triton, tl=tl, libdevice=libdevice)
    exec(compile(SOURCE, name, 'exec'), module.__dict__)
    return module.pack, module.unpack


def pack(torch, value):
    if value.dtype != torch.bfloat16 or not value.numel():
        raise ValueError('Nonempty represented BF16 activation required')
    contiguous = value.detach().contiguous()
    count = value.numel()
    groups = (count + 255) // 256
    codes = torch.empty((groups, 256), dtype=torch.int8, device=value.device)
    scale = torch.empty(groups, dtype=torch.float32, device=value.device)
    kernels()[0][(groups,)](contiguous, codes, scale, count, num_warps=4, enable_fp_fusion=False)
    return codes, scale, tuple(value.shape)


def unpack(torch, packed):
    codes, scale, shape = packed
    count = math.prod(shape)
    result = torch.empty(shape, dtype=torch.bfloat16, device=codes.device)
    kernels()[1][((count + 1023) // 1024,)](codes, scale, result, count,
                                               num_warps=4, enable_fp_fusion=False)
    return result
