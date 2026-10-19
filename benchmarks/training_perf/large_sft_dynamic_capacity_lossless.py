"""Runtime-capacity sibling of the screened bounded integer codec.

Do not specialize on record escape counts. Warm compile actual represented
value counts without launching or changing the original native warm record.
Keep every capacity, overflow and before-decode validation gate intact.
"""
from functools import lru_cache
from types import FunctionType

try:
    from . import large_sft_bounded_lossless as parent
except ImportError:
    import large_sft_bounded_lossless as parent

native=parent.native
warm_capacity=parent.warm_capacity
decode=parent.decode
BEFORE='@triton.jit\ndef pack(X,MAP,PREFIX,OUT,FINALMAP,N:tl.constexpr,CAPACITY:tl.constexpr,OVERFLOW):'
AFTER='@triton.jit(do_not_specialize=["CAPACITY"],do_not_specialize_on_alignment=["CAPACITY"])\ndef pack(X,MAP,PREFIX,OUT,FINALMAP,N:tl.constexpr,CAPACITY,OVERFLOW):'


def source():
    original=parent.source();assert original.count(BEFORE)==1
    changed=original.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1)==original,'Only capacity specialization/decorator changes'
    return changed


_kernels=FunctionType(parent.kernels.__wrapped__.__code__,{**parent.kernels.__wrapped__.__globals__,
    'source':source,'__file__':__file__},'kernels')
kernels=lru_cache(maxsize=1)(_kernels)
_encode=parent.Group.encode


class Group(parent.Group):
    encode=FunctionType(_encode.__code__,{**_encode.__globals__,'kernels':kernels},'encode')


_prepared=set()


def prepare(torch,value,native_packed,capacity):
    n=value.numel();assert n>0 and n%native.BLOCK==0 and type(capacity) is int and 0<=capacity<=n//native.BLOCK
    key=torch.cuda.current_device(),n
    if key in _prepared:return
    # warmup compiles but never launches in the pinned Triton3.7.1 runtime.
    # All real buffers are16B aligned. A native packed-record prefix provides
    # correctly typed/aligned placeholder pointers; no bytes are read/written.
    assert native_packed.numel()>=4
    integer=native_packed[:4].view(torch.int32)
    kernels().pack.warmup(value.view(torch.int16),integer,integer,native_packed,integer,n,capacity,integer,
        grid=((n//native.BLOCK+3)//4,),num_warps=4)
    _prepared.add(key)


def variants(torch):
    return len(kernels().pack.device_caches[torch.cuda.current_device()][0])
