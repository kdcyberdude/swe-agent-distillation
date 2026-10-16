"""Provisional D512 causal attention; retain the original BF16 repeat-KV VJP."""
from functools import lru_cache


def causal_mask(batch, head, query, key):
    return query >= key


def block_mask(torch, length, device):
    from torch.nn.attention.flex_attention import BlockMask
    blocks = (length + 127) // 128
    indices = torch.arange(blocks, dtype=torch.int32, device=device)
    partial = indices[None, None, :, None].expand(1, 1, blocks, blocks).contiguous()
    full = indices[None, None, None, :].expand(1, 1, blocks, blocks).contiguous()
    return BlockMask.from_kv_blocks(
        torch.ones((1, 1, blocks), dtype=torch.int32, device=device), partial,
        indices[None, None, :].contiguous(), full,
        BLOCK_SIZE=128, mask_mod=causal_mask)


def create(torch, *, tile=32, enabled=False):
    if enabled is not True or tile not in (16, 32, 64):
        raise ValueError('Explicit bounded D512 FlexAttention screen required')
    from torch.nn.attention.flex_attention import flex_attention
    import torch._inductor.config as config
    config.compile_threads = 2
    compiled = torch.compile(flex_attention, fullgraph=True, dynamic=False)
    options = dict(BACKEND='TRITON', BLOCK_M=tile, BLOCK_N=tile,
                   BLOCK_M1=tile, BLOCK_N1=tile, BLOCK_M2=tile, BLOCK_N2=tile,
                   num_warps=8, num_stages=1, ROWS_GUARANTEED_SAFE=True,
                   BLOCKS_ARE_CONTIGUOUS=True)

    @lru_cache(maxsize=1)
    def mask(length, device):
        return block_mask(torch, length, device)

    def attention(query, key, value):
        if (tuple(query.shape[:2]) != (1, 8) or tuple(key.shape[:2]) != (1, 1)
                or query.shape[2:] != key.shape[2:] or key.shape != value.shape
                or query.shape[-1] != 512 or not 0 < query.shape[2] <= 32768
                or any(t.dtype != torch.bfloat16 or not t.is_cuda or t.device != query.device
                       or t.stride(-1) != 1 for t in (query, key, value))):
            raise ValueError('Fixed unpadded E2B BF16 global8:1 D512 contract required')
        def repeat(tensor):
            batch, heads, tokens, dimension = tensor.shape
            return tensor[:, :, None, :, :].expand(batch, heads, 8, tokens, dimension).reshape(
                batch, heads * 8, tokens, dimension)
        return compiled(query, repeat(key), repeat(value), scale=1.,
                        block_mask=mask(query.shape[2], query.device),
                        kernel_options=options).transpose(1, 2)
    return attention
