"""GPU4-only bounded lossless codec without a host escape-count readback.

Reserve space for25percent escaped exponent blocks. The GPU asserts the
bound and independently masks every escape store; overflow aborts the run.
Native integer classification, packing and decoding otherwise stay unchanged.
"""
from contextlib import contextmanager
from functools import lru_cache
import inspect
import textwrap
from types import FunctionType

try:
    from . import large_sft_lossless_boundary as parent
except ImportError:
    import large_sft_lossless_boundary as parent

DIVISOR=4


def replace(source,seams):
    changed=source
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==source
    return changed


def kernel_source():
    return replace(parent.KERNEL_SOURCE,[
        ('def pack(X,MAP,PREFIX,OUT,FINALMAP,N:tl.constexpr):',
         'def pack(X,MAP,PREFIX,OUT,FINALMAP,N:tl.constexpr,CAPACITY:tl.constexpr):'),
        ('upper,live&escape[:,None])',
         'upper,live&escape[:,None]&(ordinal[:,None]<CAPACITY))'),
    ])


def encode_source():
    return replace(textwrap.dedent(inspect.getsource(parent.encode)),[
        ('    escaped = int(prefix[-1].item())',
         "    escaped = (blocks+DIVISOR-1)//DIVISOR\n"
         "    torch._assert_async(prefix[-1] <= escaped,'Fixed lossless codec escape capacity exceeded')"),
        ('packed[header:].view(torch.int32),n,num_warps=4)',
         'packed[header:].view(torch.int32),n,escaped,num_warps=4)'),
        ('header=header,escaped_blocks=escaped)',
         'header=header,escape_capacity_blocks=escaped)'),
    ])


_kernels=parent.kernels.__wrapped__
kernels=lru_cache(maxsize=1)(FunctionType(_kernels.__code__,{**_kernels.__globals__,
    'KERNEL_SOURCE':kernel_source(),'__file__':__file__},'kernels'))
_scope={**vars(parent),'kernels':kernels,'DIVISOR':DIVISOR}
exec(compile(encode_source(),__file__+':bounded_integer_encode_no_host_scalar','exec'),_scope)
encode=_scope['encode']
decode=parent.decode


@contextmanager
def binding():
    original=parent.encode;calls=0
    proof=dict(physical_gpu=4,escape_capacity_divisor=DIVISOR,encodes=0,restored=False,
        host_escape_count_readback=False,overflow_policy='current-stream CUDA assertion plus independent store bound')
    def selected(torch,value):
        nonlocal calls
        if value.device.index!=4:return original(torch,value)
        calls+=1
        return encode(torch,value)
    parent.encode=selected
    try:yield proof
    finally:
        assert parent.encode is selected
        parent.encode=original;proof.update(encodes=calls,restored=True)
