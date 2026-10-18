"""Read a block-aligned BF16 field without decoding its entire MLP record.

Only integer addressing changes from the retained lossless decoder. This does
not consume a cache record or establish its lifetime/ownership in training.
"""
from functools import lru_cache
import linecache
from pathlib import Path
from types import ModuleType

try:
    from . import large_sft_lossless_boundary as codec
except ImportError:
    import large_sft_lossless_boundary as codec


def source():
    original=codec.KERNEL_SOURCE[codec.KERNEL_SOURCE.index('@triton.jit\ndef unpack('):]
    changes=[
        ('def unpack(IN,MAP,X,N:tl.constexpr):','def unpack_slice(IN,MAP,X,N:tl.constexpr,OFFSET:tl.constexpr,COUNT:tl.constexpr):'),
        ('    block=tl.program_id(0)*4+tl.arange(0,4)','    block=OFFSET//128+tl.program_id(0)*4+tl.arange(0,4)'),
        ('    live=i<N','    live=(i>=OFFSET)&(i<OFFSET+COUNT)'),
        ('    tl.store(X+i,','    tl.store(X+i-OFFSET,'),
        ('    tl.store(X+i+1,','    tl.store(X+i+1-OFFSET,'),
    ]
    changed=original
    for before,after in changes:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    assert inverse==original,'Only block selection/output addressing may change'
    return changed


def validate(metadata,packed_bytes,offset,count):
    n,header,escapes=(metadata[k] for k in ('values','header','escaped_blocks'))
    assert all(type(v) is int for v in (n,header,escapes,packed_bytes,offset,count))
    assert n>0 and n%128==0 and 0<=escapes<=n//128
    assert header==n*3//2+escapes*64 and packed_bytes==header+n//128*4
    assert offset>=0 and count>0 and offset%128==count%128==0 and offset+count<=n


@lru_cache(maxsize=1)
def kernel():
    import triton
    import triton.language as tl
    assert triton.__version__=='3.7.1'
    text=source();name=str(Path(__file__).resolve())+':lossless_slice'
    linecache.cache[name]=(len(text),None,text.splitlines(True),name)
    module=ModuleType('sft_lossless_slice');module.__file__=name;module.__dict__.update(triton=triton,tl=tl)
    exec(compile(text,name,'exec'),module.__dict__)
    return module.unpack_slice


def decode(torch,packed,metadata,offset,count):
    assert packed.is_cuda and packed.dtype==torch.uint8 and packed.is_contiguous()
    validate(metadata,packed.numel(),offset,count)
    output=torch.empty(count,device=packed.device,dtype=torch.bfloat16)
    kernel()[((count//128+3)//4,)](packed,packed[metadata['header']:].view(torch.int32),
        output.view(torch.int16),metadata['values'],offset,count,num_warps=4)
    return output
