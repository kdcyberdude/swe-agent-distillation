"""Two bounded native BF16/F32 primal layouts with fewer QK partial products."""
from functools import lru_cache

CONFIGS = {'q32-k32-d512': (32, 32, 512, 8), 'q32-k64-d256': (32, 64, 256, 8)}


@lru_cache(maxsize=1)
def provider():
    from small_sft_forward_resources import native
    return native()


def forward(torch, query, key, value, *, case):
    if case not in CONFIGS:
        raise ValueError('Explicit bounded QK layout required')
    if (query.ndim != 4 or query.shape[0] != 1 or query.shape[2:] != (8, 512)
            or not 0 < query.shape[1] <= 32768
            or any(t.shape != query.shape or t.dtype != torch.bfloat16
                   or t.device != query.device or t.stride(-1) != 1 for t in (query, key, value))):
        raise ValueError('Original naturalT BF16 BSHD8 D512 required')
    rows, columns, reduction, warps = CONFIGS[case]
    length = query.shape[1]
    output = torch.empty(query.shape, device=query.device, dtype=torch.bfloat16)
    lse = torch.empty((1, 8, length), device=query.device, dtype=torch.float32)
    launch = provider().kernel()[((length+rows-1)//rows, 8)](
        query, key, value, output, lse, length,
        *query.stride()[1:3], *key.stride()[1:3], *value.stride()[1:3],
        rows, columns, reduction, num_warps=warps, num_stages=1, enable_fp_fusion=False)
    return output, lse, launch
