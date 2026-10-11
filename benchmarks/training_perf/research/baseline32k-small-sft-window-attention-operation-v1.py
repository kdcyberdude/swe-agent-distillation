"""Default-off local Gemma4 attention using the installed native window primitive.

Operation only: one unpadded document, no cache, dropout or score modification.
Inputs are original post-normalization/RoPE BF16 Q/K/V. Output is B,T,H,D.
"""

WINDOW = 512
SCALE = 1.0


def allowed(query, key):
    return key <= query and key > query - WINDOW


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit native-window operation admission required')

    class Window(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, key, value):
            # The generated low-level autograd rule omits window_size. Supply
            # our own first-order backward so FW and VJP use the same mask.
            output, lse, seed, offset, maximum_q, maximum_k = (
                torch.ops.aten._efficient_attention_forward(
                    query, key, value, None, None, None, None, None,
                    0.0, 1, True, scale=SCALE, window_size=WINDOW))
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
                scale=SCALE, num_splits_key=None, window_size=WINDOW,
                shared_storage_dqdkdv=False)
            return tuple(gradient if needed else None for gradient, needed
                         in zip((dq, dk, dv), ctx.needs_input_grad))

    def attention(query, key, value):
        if (query.ndim != 4 or key.ndim != 4 or value.ndim != 4
                or tuple(query.shape[:2]) != (1, 8)
                or tuple(key.shape[:2]) != (1, 1)
                or key.shape != value.shape
                or query.shape[2:] != key.shape[2:]
                or query.shape[-1] != 256 or not 0 < query.shape[2] <= 32768
                or any(t.dtype != torch.bfloat16 or not t.is_cuda
                       or t.device != query.device or t.stride(-1) != 1
                       for t in (query, key, value))):
            raise ValueError('Unpadded resident BF16 Gemma4 local8:1 D256 only')
        # Exactly HF repeat_kv's expand/reshape. Autograd retains the original
        # sum across eight query heads and across native shared-KV consumers.
        def repeat(tensor):
            batch, heads, tokens, dimension = tensor.shape
            return tensor[:, :, None, :, :].expand(
                batch, heads, 8, tokens, dimension).reshape(
                    batch, heads * 8, tokens, dimension)
        return Window.apply(query.transpose(1, 2), repeat(key).transpose(1, 2),
                            repeat(value).transpose(1, 2))

    return attention


if __name__ == '__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
