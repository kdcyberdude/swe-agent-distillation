"""Hoist immutable Q fragments without changing native contraction order."""
from functools import lru_cache
import linecache
from types import ModuleType

from small_sft_forward_resources import native

CONFIGS = {'q64-resident':64, 'q32-resident':32}


def source():
    original = native().SOURCE
    before = '    all_features=tl.arange(0,512)\n'
    after = before+''.join(
        f'    q{i}=tl.load(Q+rows[:,None]*QS+head*QH+({i}*R+feature)[None,:],rows[:,None]<T,other=0)\n'
        for i in range(8))
    old_loop = '''        for part in range(512//R):
            d=part*R+feature
            q=tl.load(Q+rows[:,None]*QS+head*QH+d[None,:],rows[:,None]<T,other=0)
            k=tl.load(K+keys[None,:]*KS+head*KH+d[:,None],keys[None,:]<T,other=0)
            score=tl.dot(q,k,score)
'''
    new_loop = ''.join(f'''        d={i}*R+feature
        k=tl.load(K+keys[None,:]*KS+head*KH+d[:,None],keys[None,:]<T,other=0)
        score=tl.dot(q{i},k,score)
''' for i in range(8))
    edits = [(before, after), (old_loop, new_loop)]
    changed = original
    for a, b in edits:
        if changed.count(a) != 1:
            raise ValueError('Exact original BF16/F32 forward equation required')
        changed = changed.replace(a, b, 1)
    inverse = changed
    for a, b in reversed(edits):
        inverse = inverse.replace(b, a, 1)
    if inverse != original:
        raise ValueError('Resident Q source inverse failed')
    return changed


@lru_cache(maxsize=1)
def kernel():
    import triton
    import triton.language as tl
    text = source(); name = __file__+':kernel'
    linecache.cache[name] = (len(text), None, text.splitlines(True), name)
    module = ModuleType('resident_Q_native_primal')
    module.__dict__.update(triton=triton, tl=tl)
    exec(compile(text, name, 'exec'), module.__dict__)
    return module.forward


def forward(torch, query, key, value, *, case):
    if (case not in CONFIGS or query.ndim != 4 or query.shape[0] != 1
            or query.shape[2:] != (8, 512) or not 0 < query.shape[1] <= 32768
            or any(t.shape != query.shape or t.dtype != torch.bfloat16
                   or t.device != query.device or t.stride(-1) != 1 for t in (query, key, value))):
        raise ValueError('Explicit native BF16 BSHD8 D512 resident-Q layout required')
    rows = CONFIGS[case]; length = query.shape[1]
    output = torch.empty(query.shape, device=query.device, dtype=torch.bfloat16)
    lse = torch.empty((1, 8, length), device=query.device, dtype=torch.float32)
    launch = kernel()[((length+rows-1)//rows, 8)](query, key, value, output, lse, length,
        *query.stride()[1:3], *key.stride()[1:3], *value.stride()[1:3],
        rows, 64, 64, num_warps=8, num_stages=1, enable_fp_fusion=False)
    return output, lse, launch
