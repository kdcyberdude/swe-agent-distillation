"""Keep bounded integer codec formulas, compile capacity as a runtime scalar.

The earlier model generated1731 kernels by specializing every warm escape
capacity. Only N remains constexpr; capacity value/alignment specialization is
disabled. Original masked writes and sealed overflow checks stay unchanged.
"""
from functools import lru_cache
import linecache
from pathlib import Path
from types import FunctionType,ModuleType

try:
    from . import large_sft_bounded_lossless as parent
except ImportError:
    import large_sft_bounded_lossless as parent

native=parent.native
warm_capacity=parent.warm_capacity
decode=parent.decode


def source():
    original=parent.source();changed=original
    seams=[('@triton.jit\ndef pack(',
        "@triton.jit(do_not_specialize=['CAPACITY'],do_not_specialize_on_alignment=['CAPACITY'])\ndef pack("),
        ('N:tl.constexpr,CAPACITY:tl.constexpr,OVERFLOW','N:tl.constexpr,CAPACITY,OVERFLOW')]
    for before,after in seams:
        assert changed.count(before)==1
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


@lru_cache(maxsize=1)
def kernels():
    import triton
    import triton.language as tl
    assert triton.__version__=='3.7.1'
    code=source();name=str(Path(__file__).resolve())+':runtime_capacity'
    linecache.cache[name]=(len(code),None,code.splitlines(True),name)
    module=ModuleType('large_sft_runtime_capacity_codec');module.__file__=name
    module.__dict__.update(triton=triton,tl=tl)
    exec(compile(code,name,'exec'),module.__dict__)
    return module


class Group(parent.Group):
    encode=FunctionType(parent.Group.encode.__code__,{**parent.Group.encode.__globals__,'kernels':kernels},'encode')
