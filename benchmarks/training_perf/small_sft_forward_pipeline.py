"""One inner Q/K feature-loop pipeline hint; original D512 BF16/F32 equations."""
from functools import lru_cache

try:
    from . import small_sft_forward_resources as parent
except ImportError:
    import small_sft_forward_resources as parent

CONFIGS = {'inner2': (64, 64, 8, 512, False)}
BEFORE = '    for part in range(512//R):'
AFTER = '    for part in tl.range(512//R, num_stages=2):'
native = parent.native


def rewrite(source):
    if source.count(BEFORE) != 1:
        raise ValueError('Exact original feature contraction loop required')
    return source.replace(BEFORE, AFTER, 1)


def source():
    return rewrite(native().SOURCE)


@lru_cache(maxsize=1)
def module():
    result = native()
    result.SOURCE = rewrite(result.SOURCE)
    return result


def kernel():
    return module().kernel()


def forward(torch, q, k, v, *, case):
    if case != 'inner2':
        raise ValueError('Only the bounded inner two-stage pipeline is admitted')
    length = q.shape[1]
    output = torch.empty((1,length,8,512), device=q.device, dtype=torch.bfloat16)
    lse = torch.empty((1,8,length), device=q.device, dtype=torch.float32)
    launch = kernel()[((length+63)//64,8)](q,k,v,output,lse,length,
        *q.stride()[1:3],*k.stride()[1:3],*v.stride()[1:3],64,64,64,
        num_warps=8, num_stages=1, enable_fp_fusion=False)
    return output,lse,launch
