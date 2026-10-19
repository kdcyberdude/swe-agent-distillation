"""Lossless BF16 records with declared capacity and a deferred overflow gate.

Keep native classify/prefix/pack/unpack formulas. Reserve escape capacity from
a separate warm control; mask excess escape writes and reject the entire
sealed group before any decode. Encoding never reads a device scalar on CPU.
No model integration or throughput claim is implied by this helper.
"""
from functools import lru_cache
import linecache
from pathlib import Path
from types import ModuleType

try:
    from . import large_sft_lossless_boundary as native
except ImportError:
    import large_sft_lossless_boundary as native

SEAMS=(
    ('def pack(X,MAP,PREFIX,OUT,FINALMAP,N:tl.constexpr):',
     'def pack(X,MAP,PREFIX,OUT,FINALMAP,N:tl.constexpr,CAPACITY:tl.constexpr,OVERFLOW):'),
    ('upper,live&escape[:,None])','upper,live&escape[:,None]&(ordinal[:,None]<CAPACITY))'),
    ('    tl.store(FINALMAP+block,tl.where(escape,ordinal,mapping),block<N//128)\n',
     '    tl.store(FINALMAP+block,tl.where(escape,ordinal,mapping),block<N//128)\n'
     '    excess=tl.sum(((block<N//128)&escape&(ordinal>=CAPACITY)).to(tl.int32),0)\n'
     '    tl.atomic_or(OVERFLOW,1,mask=excess>0,sem="relaxed")\n'),
)


def source():
    original=native.KERNEL_SOURCE;changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original,'Only escape-write capacity guard and overflow publication change'
    return changed


@lru_cache(maxsize=1)
def kernels():
    import triton
    import triton.language as tl
    assert triton.__version__=='3.7.1'
    code=source();name=str(Path(__file__).resolve())+':bounded_lossless'
    linecache.cache[name]=(len(code),None,code.splitlines(True),name)
    module=ModuleType('sft_bounded_lossless');module.__file__=name
    module.__dict__.update(triton=triton,tl=tl)
    exec(compile(code,name,'exec'),module.__dict__)
    return module


def warm_capacity(escaped,blocks):
    assert type(escaped) is int and type(blocks) is int and 0<=escaped<=blocks and blocks>0
    return min(blocks,escaped+max(64,(blocks+99)//100))


class Group:
    def __init__(self,torch,device):
        self.torch,self.device=torch,device;self.stream=torch.cuda.current_stream(device)
        self.overflow=torch.zeros(1,dtype=torch.int32,device=device)
        self.state='open';self.records=[]

    def encode(self,value,capacity):
        torch=self.torch
        assert self.state=='open' and torch.cuda.current_stream(self.device)==self.stream
        assert value.is_cuda and value.device==self.device and value.dtype==torch.bfloat16 and value.is_contiguous()
        n=value.numel();assert n>0 and n%native.BLOCK==0
        blocks=n//native.BLOCK;assert type(capacity) is int and 0<=capacity<=blocks
        mapping=torch.empty(blocks,device=self.device,dtype=torch.int32)
        native.kernels().classify[((blocks+3)//4,)](value.view(torch.int16),mapping,n,num_warps=4)
        prefix=torch.cumsum((mapping>=0).to(torch.int32),0,dtype=torch.int32)
        header=n*3//2+capacity*(native.BLOCK//2)
        packed=torch.empty(header+blocks*4,device=self.device,dtype=torch.uint8)
        kernels().pack[((blocks+3)//4,)](value.view(torch.int16),mapping,prefix,packed,
            packed[header:].view(torch.int32),n,capacity,self.overflow,num_warps=4)
        metadata=dict(shape=tuple(value.shape),values=n,header=header,reserved_escape_blocks=capacity,group=self)
        self.records.append(metadata)
        return packed,metadata

    def check(self):
        assert self.state=='open' and self.records and self.torch.cuda.current_stream(self.device)==self.stream
        self.state='sealed'
        if int(self.overflow.item()):
            self.state='failed'
            raise RuntimeError('Lossless record escape capacity exceeded')
        self.state='passed'


def decode(torch,packed,metadata):
    group=metadata['group']
    assert group.torch is torch and group.state=='passed' and any(row is metadata for row in group.records),'Validate the sealed group before decode'
    assert torch.cuda.current_stream(group.device)==group.stream
    return native.decode(torch,packed,metadata)
