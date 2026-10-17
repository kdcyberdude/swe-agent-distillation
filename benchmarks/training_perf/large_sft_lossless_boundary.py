"""Experimental bitwise BF16 boundary storage; no floating-point arithmetic.

Each128-value block stores sign/mantissa bytes and exponent-offset nibbles.
Blocks spanning more than16 exponents retain the other exponent nibble too.
A signed32-bit block map records either the exponent base or escape index.
This module is not installed in a training worker.
"""
from functools import lru_cache
import linecache
from pathlib import Path
from types import ModuleType

BLOCK = 128
KERNEL_SOURCE = '''@triton.jit
def classify(X,MAP,N:tl.constexpr):
    block=tl.program_id(0)*4+tl.arange(0,4)
    i=block[:,None]*128+tl.arange(0,128)[None,:]
    bits=tl.load(X+i,i<N,other=0).to(tl.uint16).to(tl.int32)
    exponent=(bits>>7)&255
    lo=tl.min(exponent,1)
    hi=tl.max(exponent,1)
    tl.store(MAP+block,tl.where(hi-lo<=15,-lo-1,0),block<N//128)

@triton.jit
def pack(X,MAP,PREFIX,OUT,FINALMAP,N:tl.constexpr):
    block=tl.program_id(0)*4+tl.arange(0,4)
    lane=tl.arange(0,64)
    i=block[:,None]*128+2*lane[None,:]
    live=i<N
    a=tl.load(X+i,live,other=0).to(tl.uint16).to(tl.int32)
    b=tl.load(X+i+1,live,other=0).to(tl.uint16).to(tl.int32)
    mapping=tl.load(MAP+block,block<N//128,other=-1)
    ordinal=tl.load(PREFIX+block,block<N//128,other=0)-1
    escape=mapping>=0
    base=tl.where(escape,0,-mapping-1)[:,None]
    ea=(a>>7)&255
    eb=(b>>7)&255
    tl.store(OUT+i,(a&127)|((a>>8)&128),live)
    tl.store(OUT+i+1,(b&127)|((b>>8)&128),live)
    nibble=((ea-base)&15)|(((eb-base)&15)<<4)
    tl.store(OUT+N+block[:,None]*64+lane[None,:],nibble,live)
    upper=(ea>>4)|((eb>>4)<<4)
    tl.store(OUT+N*3//2+ordinal[:,None]*64+lane[None,:],upper,live&escape[:,None])
    tl.store(FINALMAP+block,tl.where(escape,ordinal,mapping),block<N//128)

@triton.jit
def unpack(IN,MAP,X,N:tl.constexpr):
    block=tl.program_id(0)*4+tl.arange(0,4)
    lane=tl.arange(0,64)
    i=block[:,None]*128+2*lane[None,:]
    live=i<N
    mapping=tl.load(MAP+block,block<N//128,other=-1)
    escape=mapping>=0
    base=tl.where(escape,0,-mapping-1)[:,None]
    low=tl.load(IN+N+block[:,None]*64+lane[None,:],live,other=0).to(tl.int32)
    upper=tl.load(IN+N*3//2+mapping[:,None]*64+lane[None,:],live&escape[:,None],other=0).to(tl.int32)
    ea=tl.where(escape[:,None],(low&15)|((upper&15)<<4),(low&15)+base)
    eb=tl.where(escape[:,None],(low>>4)|((upper>>4)<<4),(low>>4)+base)
    a=tl.load(IN+i,live,other=0).to(tl.int32)
    b=tl.load(IN+i+1,live,other=0).to(tl.int32)
    tl.store(X+i,(a&127)|((a&128)<<8)|(ea<<7),live)
    tl.store(X+i+1,(b&127)|((b&128)<<8)|(eb<<7),live)
'''


@lru_cache(maxsize=1)
def kernels():
    import triton
    import triton.language as tl
    assert triton.__version__ == '3.7.1'
    name = str(Path(__file__).resolve())+':lossless_boundary'
    linecache.cache[name] = (len(KERNEL_SOURCE),None,KERNEL_SOURCE.splitlines(True),name)
    module = ModuleType('sft_lossless_boundary')
    module.__file__ = name
    module.__dict__.update(triton=triton,tl=tl)
    exec(compile(KERNEL_SOURCE,name,'exec'),module.__dict__)
    return module


def encode(torch,value):
    assert value.is_cuda and value.dtype == torch.bfloat16 and value.is_contiguous()
    n = value.numel()
    assert n > 0 and n % BLOCK == 0
    blocks = n//BLOCK
    mapping = torch.empty(blocks,device=value.device,dtype=torch.int32)
    kernel = kernels()
    kernel.classify[((blocks+3)//4,)](value.view(torch.int16),mapping,n,num_warps=4)
    prefix = torch.cumsum((mapping >= 0).to(torch.int32),0,dtype=torch.int32)
    escaped = int(prefix[-1].item())
    header = n*3//2+escaped*(BLOCK//2)
    packed = torch.empty(header+blocks*4,device=value.device,dtype=torch.uint8)
    kernel.pack[((blocks+3)//4,)](value.view(torch.int16),mapping,prefix,packed,
        packed[header:].view(torch.int32),n,num_warps=4)
    return packed,dict(shape=tuple(value.shape),values=n,header=header,escaped_blocks=escaped)


def decode(torch,packed,metadata):
    assert packed.is_cuda and packed.dtype == torch.uint8 and packed.is_contiguous()
    n,header = metadata['values'],metadata['header']
    output = torch.empty(metadata['shape'],device=packed.device,dtype=torch.bfloat16)
    kernels().unpack[(((n//BLOCK)+3)//4,)](packed,packed[header:].view(torch.int32),
        output.view(torch.int16),n,num_warps=4)
    return output
