"""Native dense-mask primal with local512 input VJP on the same output/LSE.

Diagnostic hypothesis only. Callers must supply the verified single-document
causal512 mask; this is not an arbitrary-mask attention API. The forward follows
PyTorch cf30153 attention.cpp boolean conversion/alignment and CUDA dispatch.
"""


def prepare_bias(torch, mask, dtype, heads):
    bias = torch.where(mask, 0.0, torch.tensor(float('-inf'), dtype=dtype, device=mask.device))
    if bias.stride(-1) != 1 or any(stride % 8 for stride in bias.stride()[:-1]):
        length = bias.shape[-1]
        bias = torch.nn.functional.pad(bias, (0, 8 - length % 8))[..., :length]
    return bias.expand(1, heads, mask.shape[-2], mask.shape[-1])


def create(torch, *, mask, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit hybrid diagnostic selection required')
    if mask.dtype != torch.bool or mask.requires_grad or mask.ndim != 4 or tuple(mask.shape[:2]) != (1, 1):
        raise ValueError('Verified unpadded causal512 boolean mask required')

    class NativeForwardWindowBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, key, value, mask):
            bias = prepare_bias(torch, mask, query.dtype, query.shape[2])
            output, lse, seed, offset, maximum_q, maximum_k = torch.ops.aten._efficient_attention_forward(
                query, key, value, bias, None, None, None, None,
                0.0, 0, True, scale=1.0)
            ctx.save_for_backward(query, key, value, output, lse, seed, offset)
            ctx.maximum_q, ctx.maximum_k = maximum_q, maximum_k
            return output

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            query, key, value, output, lse, seed, offset = ctx.saved_tensors
            dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward(
                incoming, query, key, value, None, output, None, None,
                ctx.maximum_q, ctx.maximum_k, lse, 0.0, seed, offset, 1, False,
                scale=1.0, num_splits_key=None, window_size=512,
                shared_storage_dqdkdv=False)
            return tuple(g if needed else None for g, needed in zip((dq, dk, dv), ctx.needs_input_grad)) + (None,)

    def attention(query, key, value):
        if (tuple(query.shape[:2]) != (1, 8) or tuple(key.shape[:2]) != (1, 1)
                or query.shape[2:] != key.shape[2:] or key.shape != value.shape
                or query.shape[-1] != 256 or not 0 < query.shape[2] <= 32768
                or tuple(mask.shape[2:]) != (query.shape[2], query.shape[2])
                or any(t.dtype != torch.bfloat16 or not t.is_cuda or t.device != mask.device
                       or t.stride(-1) != 1 for t in (query, key, value))):
            raise ValueError('Single-document Gemma E2B BF16 local8:1 D256 only')
        # Exactly HF repeat_kv: retain its represented BF16 head-sum backward.
        def repeat(tensor):
            batch, heads, tokens, dimension = tensor.shape
            return tensor[:, :, None, :, :].expand(batch, heads, 8, tokens, dimension).reshape(
                batch, heads * 8, tokens, dimension)
        return NativeForwardWindowBackward.apply(query.transpose(1, 2),
                                                  repeat(key).transpose(1, 2),
                                                  repeat(value).transpose(1, 2), mask)

    return attention
