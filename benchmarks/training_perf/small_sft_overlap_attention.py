"""Numerically screened local512 primal; batches retain the original mask.

Only the native forward is divided into overlapping query/key blocks. The
original native window VJP still sees the complete document and shared KV.
No framework import, model load, or GPU access occurs on import.
"""

BLOCK = 256
HALO = 512


def packed_forward(torch, query, key, value, mask):
    length = query.shape[1]
    blocks = (length + BLOCK - 1) // BLOCK
    padding = blocks * BLOCK - length
    q = torch.nn.functional.pad(query, (0, 0, 0, 0, 0, padding)).reshape(
        blocks, BLOCK, 8, 256)

    def overlapping(tensor):
        padded = torch.nn.functional.pad(tensor.transpose(1, 2), (0, 0, HALO, padding))
        return padded.unfold(2, BLOCK + HALO, BLOCK)[0].permute(1, 3, 0, 2)

    k, v = overlapping(key), overlapping(value)
    starts = torch.arange(blocks, device=query.device) * BLOCK
    rows = starts[:, None] + torch.arange(BLOCK, device=query.device)
    columns = starts[:, None] - HALO + torch.arange(BLOCK + HALO, device=query.device)
    legal = mask[0, 0, rows.clamp(max=length - 1)[:, :, None],
                 columns.clamp(min=0, max=length - 1)[:, None, :]]
    legal &= (columns[:, None, :] >= 0) & (columns[:, None, :] < length)
    # Padded query outputs are discarded; give each a finite dummy softmax.
    legal |= (rows[:, :, None] >= length) & (columns[:, None, :] == length - 1)
    bias = torch.where(legal, 0., torch.tensor(-float('inf'), dtype=query.dtype,
                                            device=query.device)).unsqueeze(1).expand(-1, 8, -1, -1)
    out, lse, seed, offset, _, _ = torch.ops.aten._efficient_attention_forward(
        q, k, v, bias, None, None, None, None, 0., 0, True, scale=1.)
    output = out.reshape(1, blocks * BLOCK, 8, 256)[:, :length].contiguous()
    aligned_length = (length + 31) // 32 * 32
    logsumexp = lse.transpose(0, 1).reshape(1, 8, blocks * BLOCK)[:, :, :aligned_length].contiguous()
    return output, logsumexp, seed, offset


def create(torch, *, mask, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit overlapping-forward experiment required')

    class Attention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, key, value, mask):
            output, lse, seed, offset = packed_forward(torch, query, key, value, mask)
            ctx.save_for_backward(query, key, value, output, lse, seed, offset)
            return output

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            query, key, value, output, lse, seed, offset = ctx.saved_tensors
            length = query.shape[1]
            dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward(
                incoming, query, key, value, None, output, None, None,
                length, length, lse, 0., seed, offset, 1, False, scale=1.,
                num_splits_key=None, window_size=512, shared_storage_dqdkdv=False)
            return tuple(g if needed else None for g, needed in
                         zip((dq, dk, dv), ctx.needs_input_grad)) + (None,)

    def attention(query, key, value):
        if (tuple(query.shape[:2]) != (1, 8) or tuple(key.shape[:2]) != (1, 1)
                or query.shape[2:] != key.shape[2:] or key.shape != value.shape
                or query.shape[-1] != 256 or not 0 < query.shape[2] <= 32768
                or tuple(mask.shape) != (1, 1, query.shape[2], query.shape[2])
                or mask.dtype != torch.bool or mask.requires_grad
                or any(t.dtype != torch.bfloat16 or not t.is_cuda or t.device != mask.device
                       or t.stride(-1) != 1 for t in (query, key, value))):
            raise ValueError('Fixed unpadded E2B BF16 local8:1 D256 contract required')
        def repeat(tensor):
            batch, heads, tokens, dimension = tensor.shape
            return tensor[:, :, None, :, :].expand(batch, heads, 8, tokens, dimension).reshape(
                batch, heads * 8, tokens, dimension)
        return Attention.apply(query.transpose(1, 2), repeat(key).transpose(1, 2),
                               repeat(value).transpose(1, 2), mask)
    return attention
