"""Exact12-bit BF16 load prototype; native128-byte block stride is retained."""
import triton
import triton.language as tl


@triton.jit
def load_bits(payload, metadata, index, mask):
    group=index//64
    position=index%64
    base=tl.load(metadata+group,mask,other=0).to(tl.uint32)
    packed=base!=0
    bit=position*12
    word=bit//16
    shift=bit%16
    low=tl.load(payload+group*64+word,mask&packed,other=0).to(tl.uint32)
    high=tl.load(payload+group*64+word+1,mask&packed&(shift>4),other=0).to(tl.uint32)
    code=((low>>shift)|(high<<(16-shift)))&4095
    offset=code>>8
    exponent=tl.where(offset==15,0,base+offset)
    restored=(code&127)|((code&128)<<8)|(exponent<<7)
    raw=tl.load(payload+index,mask&~packed,other=0).to(tl.uint32)
    return tl.where(packed,restored,raw).to(tl.uint16)


@triton.jit
def decompress(payload, metadata, output, count:tl.constexpr, block:tl.constexpr):
    index=tl.program_id(0)*block+tl.arange(0,block)
    tl.store(output+index,load_bits(payload,metadata,index,index<count),index<count)


@triton.jit
def checksum(payload, metadata, output, count:tl.constexpr, packed:tl.constexpr, block:tl.constexpr):
    index=tl.program_id(0)*block+tl.arange(0,block)
    if packed:
        bits=load_bits(payload,metadata,index,index<count)
    else:
        bits=tl.load(payload+index,index<count,other=0)
    value=bits.to(tl.bfloat16,bitcast=True).to(tl.float32)
    tl.store(output+tl.program_id(0),tl.sum(value,0))
