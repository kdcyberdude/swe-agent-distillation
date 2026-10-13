"""Joined attention with one separate-rounding probability decomposition kernel.

No arithmetic terms are dropped. CUDA binding is lazy; source construction and
CPU imports do not access a GPU. Numerical qualification remains independent.
"""
import ast
from functools import lru_cache
import hashlib
import inspect
from pathlib import Path

try:
    from . import large_sft_joined_attention as joined
except ImportError:
    import large_sft_joined_attention as joined

JOINED_SHA = '21156dcd3baab202cfcaa35da67a14bf45c0f9f393a82cbadc539a0512d7c8df'
LENGTHS = joined.LENGTHS
BEFORE = '''        high = value.to(torch.bfloat16)
        low = (value - high.float()).to(torch.bfloat16)
'''
AFTER = '''        high, low = _probability_pack(torch, value)
'''
MASK_BEFORE = '            p = p.masked_fill(~mask, -float("inf")).softmax(-1)\n'
MASK_AFTER = '            p = p.masked_fill_(~mask, -float("inf")).softmax(-1)\n'
SEAMS = ((BEFORE, AFTER), (MASK_BEFORE, MASK_AFTER))
KERNEL_SOURCE = '''@triton.jit
def _kernel(P,HIGH,LOW,N,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    live=i<N
    p=tl.load(P+i,live,other=0).to(tl.float32)
    high=p.to(tl.bfloat16,fp_downcast_rounding="rtne")
    residual=tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;","=f,f,f",
        [p,high.to(tl.float32)],dtype=tl.float32,is_pure=True,pack=1)
    low=residual.to(tl.bfloat16,fp_downcast_rounding="rtne")
    tl.store(HIGH+i,high,live)
    tl.store(LOW+i,low,live)
'''


def source():
    if hashlib.sha256(Path(joined.__file__).read_bytes()).hexdigest() != JOINED_SHA:
        raise ValueError('Frozen joined provider changed')
    original = joined.source()
    changed = original
    for before, after in SEAMS:
        if changed.count(before) != 1 or after in changed:
            raise ValueError('Exact probability pack/new-logit mask seam')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(SEAMS):
        inverse = inverse.replace(after, before, 1)
    if inverse != original:
        raise ValueError('Whole probability pack inverse')
    ast.parse(changed)
    return changed


@lru_cache(maxsize=1)
def bind_kernel():
    import linecache
    from types import ModuleType
    import triton
    import triton.language as tl
    if (triton.__version__ != '3.7.1' or Path(triton.__file__).resolve() !=
            Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/triton/__init__.py')):
        raise ValueError('Pinned Triton 3.7.1 required')
    name = str(Path(__file__).resolve()) + ':probability_pack'
    linecache.cache[name] = (len(KERNEL_SOURCE), None, KERNEL_SOURCE.splitlines(True), name)
    module = ModuleType('joined_probability_pack_kernel')
    module.__file__ = name
    module.__dict__.update(triton=triton, tl=tl)
    exec(compile(KERNEL_SOURCE, name, 'exec'), module.__dict__)
    return module._kernel


def probability_pack(torch, value):
    if value.dtype != torch.float32 or not value.is_contiguous():
        raise ValueError('Original contiguous FP32 probability operand required')
    high = torch.empty_like(value, dtype=torch.bfloat16)
    low = torch.empty_like(high)
    n = value.numel()
    bind_kernel()[((n + 255) // 256,)](value, high, low, n, BLOCK=256,
        num_warps=4, enable_fp_fusion=False, enable_reflect_ftz=False)
    return high, low


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit joined probability-pack admission required')
    # Reuse the exact joined factory; inject only its isolated core source/helper.
    factory = inspect.getsource(joined.create)
    before = '    module.__package__ = __package__\n'
    after = before + "    module.__dict__['_probability_pack'] = probability_pack\n"
    if factory.count(before) != 1:
        raise ValueError('Exact joined factory helper injection')
    factory = factory.replace(before, after, 1)
    counter = dict(launches=0, elements=0)
    def counted_pack(torch, value):
        output = probability_pack(torch, value)
        counter['launches'] += 1
        counter['elements'] += value.numel()
        return output
    scope = {**joined.__dict__, 'source': source, 'probability_pack': counted_pack}
    exec(compile(factory, str(__file__) + ':factory', 'exec'), scope)
    result = scope['create'](torch, enabled=True)
    result.probability_pack_ledger = counter
    result.candidate_arithmetic += '; probability high/residual packed in one separate-rounding kernel; newly allocated QK logits masked in place before their sole softmax consumer'
    return result
