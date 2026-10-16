"""Native causal global primal with a numerically screened key-split schedule."""


def create(torch, *, splits=None, enabled=False):
    if enabled is not True or splits not in (None, 1, 4, 8, 10, 12, 16, 20, 32):
        raise ValueError('Explicit bounded global split experiment required')

    class Global(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, key, value):
            output, lse, seed, offset, mq, mk = torch.ops.aten._efficient_attention_forward(
                query, key, value, None, None, None, None, None, 0., 1, True, scale=1.)
            ctx.save_for_backward(query, key, value, output, lse, seed, offset)
            ctx.mq, ctx.mk = mq, mk
            return output

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            query, key, value, output, lse, seed, offset = ctx.saved_tensors
            dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward(
                incoming, query, key, value, None, output, None, None,
                ctx.mq, ctx.mk, lse, 0., seed, offset, 1, False, scale=1.,
                num_splits_key=splits, shared_storage_dqdkdv=False)
            return tuple(g if needed else None for g, needed in
                         zip((dq, dk, dv), ctx.needs_input_grad))

    def attention(query, key, value):
        if (tuple(query.shape[:2]) != (1, 8) or tuple(key.shape[:2]) != (1, 1)
                or query.shape[2:] != key.shape[2:] or key.shape != value.shape
                or query.shape[-1] != 512 or not 0 < query.shape[2] <= 32768
                or any(t.dtype != torch.bfloat16 or not t.is_cuda or t.device != query.device
                       or t.stride(-1) != 1 for t in (query, key, value))):
            raise ValueError('Fixed E2B BF16 global8:1 D512 contract required')
        def repeat(tensor):
            batch, heads, tokens, dimension = tensor.shape
            return tensor[:, :, None, :, :].expand(batch, heads, 8, tokens, dimension).reshape(
                batch, heads * 8, tokens, dimension)
        return Global.apply(query.transpose(1, 2), repeat(key).transpose(1, 2),
                            repeat(value).transpose(1, 2))
    return attention
