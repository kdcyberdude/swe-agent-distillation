"""Integer-only BF16 sign/mantissa and exponent byte planes for ANS."""
from functools import lru_cache
import linecache
from pathlib import Path
from types import ModuleType


SOURCE = '''@triton.jit
def pack_words(X,Y,N:tl.constexpr):
    i=tl.program_id(0)*1024+tl.arange(0,1024)
    w=tl.load(X+i,i<N,other=0).to(tl.uint16).to(tl.int32)
    tl.store(Y+i,(w&127)|((w>>8)&128),i<N)
    tl.store(Y+N+i,(w>>7)&255,i<N)

@triton.jit
def unpack_words(X,Y,N:tl.constexpr):
    i=tl.program_id(0)*1024+tl.arange(0,1024)
    m=tl.load(X+i,i<N,other=0).to(tl.int32)
    e=tl.load(X+N+i,i<N,other=0).to(tl.int32)
    w=(m&127)|((m&128)<<8)|(e<<7)
    tl.store(Y+i,w.to(tl.uint16),i<N)
'''


@lru_cache(maxsize=1)
def kernels():
    import triton
    import triton.language as tl
    assert triton.__version__ == '3.7.1'
    name = str(Path(__file__).resolve())+':integer_byte_planes'
    linecache.cache[name] = (len(SOURCE), None, SOURCE.splitlines(True), name)
    module = ModuleType('large_sft_ANS_planes')
    module.__file__ = name
    module.__dict__.update(triton=triton, tl=tl)
    exec(compile(SOURCE, name, 'exec'), module.__dict__)
    return module


def pack(torch, value):
    assert value.is_cuda and value.dtype == torch.bfloat16 and value.is_contiguous()
    count = value.numel()
    assert count > 0
    output = torch.empty(count*2, device=value.device, dtype=torch.uint8)
    kernels().pack_words[((count+1023)//1024,)](value.view(torch.int16), output, count, num_warps=4)
    return output


def unpack(torch, value):
    assert value.is_cuda and value.dtype == torch.uint8 and value.is_contiguous()
    assert value.numel() > 0 and value.numel()%2 == 0
    count = value.numel()//2
    output = torch.empty(count, device=value.device, dtype=torch.bfloat16)
    kernels().unpack_words[((count+1023)//1024,)](value, output.view(torch.int16), count, num_warps=4)
    return output
