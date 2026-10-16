"""Opt-in native FlashAttention local512 operation for the fixed E2B fixture."""


def create(torch, *, mask, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit local FlashAttention experiment required')

    class Flash(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, key, value):
            length = query.shape[1]
            output, lse, seed, offset, _ = torch.ops.aten._flash_attention_forward(
                query, key, value, None, None, length, length, 0., True, False,
                scale=1., window_size_left=511, window_size_right=0)
            ctx.save_for_backward(query, key, value, output, lse, seed, offset)
            ctx.length = length
            return output

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            query, key, value, output, lse, seed, offset = ctx.saved_tensors
            gradients = torch.ops.aten._flash_attention_backward(
                incoming, query, key, value, output, lse, None, None,
                ctx.length, ctx.length, 0., True, seed, offset,
                scale=1., window_size_left=511, window_size_right=0)
            return tuple(g if needed else None for g, needed in
                         zip(gradients, ctx.needs_input_grad))

    def attention(query, key, value):
        if (tuple(query.shape[:2]) != (1, 8) or tuple(key.shape[:2]) != (1, 1)
                or query.shape[2:] != key.shape[2:] or key.shape != value.shape
                or query.shape[-1] != 256 or not 0 < query.shape[2] <= 32768
                or tuple(mask.shape) != (1, 1, query.shape[2], query.shape[2])
                or mask.dtype != torch.bool or mask.requires_grad
                or any(t.dtype != torch.bfloat16 or not t.is_cuda or t.device != mask.device
                       or t.stride(-1) != 1 for t in (query, key, value))):
            raise ValueError('Verified unpadded BF16 local8:1 D256 causal512 fixture required')
        # Keep HF's represented BF16 repeat-KV gradient reduction unchanged.
        def repeat(tensor):
            batch, heads, tokens, dimension = tensor.shape
            return tensor[:, :, None, :, :].expand(batch, heads, 8, tokens, dimension).reshape(
                batch, heads * 8, tokens, dimension).transpose(1, 2).contiguous()
        return Flash.apply(query.transpose(1, 2), repeat(key), repeat(value))
    return attention
