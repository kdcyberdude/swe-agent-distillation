"""Group eight shared-K/V query heads in each existing 64-row primal tile.

Each valid query/head sees the same key blocks and arithmetic. Only query and
output addressing, the query-token loop bound and LSE scatter change.
"""
from functools import lru_cache
import linecache
from types import ModuleType

try:
    from . import small_sft_forward_width as width
except ImportError:
    import small_sft_forward_width as width

CONFIGS = {'gqa_rows8': (64,64,8)}
native = width.native
EDITS = [
    ('block=tl.program_id(0);head=tl.program_id(1)', 'block=tl.program_id(0);head=0'),
    ('rows=block*M+tl.arange(0,M)', 'linear=block*M+tl.arange(0,M)\n    rows=linear//8\n    query_heads=linear%8'),
    ('tl.minimum(T,(block+1)*M)', 'tl.minimum(T,(block+1)*(M//8))'),
    ('Q+rows[:,None]*QS+head*QH+d[None,:]', 'Q+linear[:,None]*512+d[None,:]'),
    ('O+rows[:,None]*(8*512)+head*512+all_features[None,:]', 'O+linear[:,None]*512+all_features[None,:]'),
    ('LSE+head*T+rows', 'LSE+query_heads*T+rows'),
]


def source():
    original = native().SOURCE
    changed = original
    for before, after in EDITS:
        if changed.count(before) != 1:
            raise ValueError('Exact selected BF16/F32 shared-K/V primal required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(EDITS):
        inverse = inverse.replace(after, before, 1)
    if inverse != original:
        raise ValueError('Grouped-query address source inverse failed')
    return changed


@lru_cache(maxsize=1)
def kernel():
    import triton
    import triton.language as tl
    text = source()
    name = __file__+':kernel'
    linecache.cache[name] = (len(text), None, text.splitlines(True), name)
    module = ModuleType('forward_grouped_query_rows')
    module.__dict__.update(triton=triton, tl=tl)
    exec(compile(text, name, 'exec'), module.__dict__)
    return module.forward


def forward(torch, query, key, value, *, case):
    if case != 'gqa_rows8':
        raise ValueError('Only the bounded eight-head grouping is supported')
    if (query.ndim != 4 or query.shape[0] != 1 or query.shape[2:] != (8,512)
            or not 0 < query.shape[1] <= 32768 or query.stride()[1:] != (4096,512,1)
            or any(t.shape != query.shape or t.dtype != torch.bfloat16 or t.device != query.device
                   for t in (query,key,value))
            or any(t.stride()[1:] != (512,0,1) for t in (key,value))):
        raise ValueError('Fixed contiguous BSHD8 query and shared K/V D512 contract required')
    length = query.shape[1]
    output = torch.empty((1,length,8,512),device=query.device,dtype=torch.bfloat16)
    lse = torch.empty((1,8,length),device=query.device,dtype=torch.float32)
    launch = kernel()[((length*8+63)//64,)](query,key,value,output,lse,length,
        *query.stride()[1:3],*key.stride()[1:3],*value.stride()[1:3],64,64,64,
        num_warps=8,num_stages=1,enable_fp_fusion=False)
    return output,lse,launch
