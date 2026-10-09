"""Experimental E2B eager-compatible masked softmax; process-local installation."""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(S, Mask, P32, P16, N: tl.constexpr, M: tl.constexpr, H: tl.constexpr,
             MB: tl.constexpr, MH: tl.constexpr, MM: tl.constexpr, MN: tl.constexpr,
             HAS_MASK: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    score = tl.load(S + row * N + col, col < N, other=0)
    if HAS_MASK:
        offset = (row // (H * M)) * MB + ((row // M) % H) * MH + (row % M) * MM + col * MN
        mask = tl.load(Mask + offset, col < N, other=0)
        # Eager adds the mask in BF16 before its FP32 softmax.
        score = (score.to(tl.float32) + mask.to(tl.float32)).to(S.dtype.element_ty)
    score = tl.where(col < N, score.to(tl.float32), -float("inf"))
    numerator = tl.exp(score - tl.max(score, 0))
    probability = numerator / tl.sum(numerator, 0)
    tl.store(P32 + row * N + col, probability, col < N)
    tl.store(P16 + row * N + col, probability, col < N)


@triton.jit
def _backward(P, G, DS, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    probability = tl.load(P + row * N + col, col < N, other=0)
    gradient = tl.load(G + row * N + col, col < N, other=0).to(tl.float32)
    result = probability * (gradient - tl.sum(gradient * probability, 0))
    tl.store(DS + row * N + col, result, col < N)


@triton.jit
def _masked_cast(S, Mask, Out, Total: tl.constexpr, N: tl.constexpr, M: tl.constexpr,
                 H: tl.constexpr, MB: tl.constexpr, MH: tl.constexpr, MM: tl.constexpr,
                 MN: tl.constexpr, HAS_MASK: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    score = tl.load(S + index, index < Total, other=0)
    if HAS_MASK:
        row, col = index // N, index % N
        offset = (row // (H * M)) * MB + ((row // M) % H) * MH + (row % M) * MM + col * MN
        mask = tl.load(Mask + offset, index < Total, other=0)
        score = (score.to(tl.float32) + mask.to(tl.float32)).to(S.dtype.element_ty)
    tl.store(Out + index, score.to(tl.float32), index < Total)


class MaskedSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, mask):
        if scores.dtype != torch.bfloat16 or scores.ndim != 4:
            raise ValueError("This candidate requires four-dimensional BF16 attention scores")
        scores = scores.contiguous()
        b, h, m, n = scores.shape
        if n > 8192:
            raise ValueError("This initial row kernel is qualified only up to 8192 keys")
        expanded = mask.expand_as(scores) if mask is not None else None
        if expanded is not None and expanded.dtype != scores.dtype:
            raise ValueError("Mask must preserve the reference BF16 addition")
        probability32 = torch.empty_like(scores, dtype=torch.float32)
        probability16 = torch.empty_like(scores)
        _forward[(b * h * m,)](scores, expanded, probability32, probability16, n, m, h,
                              *(expanded.stride() if expanded is not None else (0, 0, 0, 0)),
                              expanded is not None, triton.next_power_of_2(n), num_warps=8)
        ctx.save_for_backward(probability32)
        return probability16

    @staticmethod
    def backward(ctx, gradient):
        probability, = ctx.saved_tensors
        gradient = gradient.contiguous()
        result = torch.empty_like(gradient)
        n = probability.shape[-1]
        _backward[(probability.numel() // n,)](probability, gradient, result, n,
                                             triton.next_power_of_2(n), num_warps=8,
                                             enable_fp_fusion=False)
        return result, None


class MaskedCast(torch.autograd.Function):
    """Fuse BF16 mask addition and FP32 conversion with the original cast VJP."""
    @staticmethod
    def forward(ctx, scores, mask):
        scores = scores.contiguous()
        b, h, m, n = scores.shape
        if scores.dtype != torch.bfloat16 or (mask is not None and mask.dtype != scores.dtype):
            raise ValueError("The native candidate preserves BF16 score/mask addition")
        expanded = mask.expand_as(scores) if mask is not None else None
        cast = torch.empty_like(scores, dtype=torch.float32)
        _masked_cast[(triton.cdiv(scores.numel(), 1024),)](scores, expanded, cast, scores.numel(),
            n, m, h, *(expanded.stride() if expanded is not None else (0, 0, 0, 0)),
            expanded is not None, 1024)
        return cast

    @staticmethod
    def backward(ctx, gradient):
        return gradient.to(torch.bfloat16), None


class ExactBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, mask):
        cast = MaskedCast.forward(None, scores, mask)
        probability = torch.softmax(cast, dim=-1)
        del cast
        ctx.save_for_backward(probability)
        return probability.to(torch.bfloat16)

    @staticmethod
    def backward(ctx, gradient):
        from softmax_backward import extension
        probability, = ctx.saved_tensors
        return extension().backward(probability, gradient.contiguous()), None


class ExactSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, mask):
        from softmax_backward import extension
        probability, probability16 = extension().forward(scores.contiguous(), mask)
        ctx.save_for_backward(probability)
        return probability16

    @staticmethod
    def backward(ctx, gradient):
        from softmax_backward import extension
        probability, = ctx.saved_tensors
        return extension().backward(probability, gradient.contiguous()), None


class RecomputeSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, mask):
        from softmax_backward import extension
        scores = scores.contiguous()
        ctx.save_for_backward(scores, mask)
        return extension().forward_recompute(scores, mask)

    @staticmethod
    def backward(ctx, gradient):
        from softmax_backward import extension
        scores, mask = ctx.saved_tensors
        return extension().backward_recompute(scores, mask, gradient.contiguous()), None


def attention(module, query, key, value, attention_mask, *, scaling, dropout=0., softcap=None,
              native=False, exact_backward=False, exact=False, padded_gemm=False, recompute=False, **kwargs):
    from transformers.models.gemma4.modeling_gemma4 import repeat_kv
    if dropout or softcap is not None:
        raise ValueError("Candidate targets E2B text attention without dropout or score softcap")
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    if padded_gemm:
        from torch.nn.functional import pad
        m, n = query.shape[-2], key.shape[-2]
        q, k = [pad(x, (0, 0, 0, (-x.shape[-2]) % 8)) for x in (query, key)]
        scores = torch.matmul(q, k.transpose(2, 3))[..., :m, :n].contiguous()
        del q, k
    else:
        scores = torch.matmul(query, key.transpose(2, 3))
    if scaling != 1.:
        scores = scores * scaling
    if recompute:
        probability = RecomputeSoftmax.apply(scores, attention_mask)
        del scores
    elif exact:
        probability = ExactSoftmax.apply(scores, attention_mask)
        del scores
    elif exact_backward:
        probability = ExactBackward.apply(scores, attention_mask)
        del scores
    elif native:
        cast = MaskedCast.apply(scores, attention_mask)
        del scores
        probability = torch.softmax(cast, dim=-1).to(torch.bfloat16)
        del cast
    else:
        probability = MaskedSoftmax.apply(scores, attention_mask)
        del scores
    if padded_gemm:
        output = torch.matmul(pad(probability, (0, (-n) % 8)), pad(value, (0, 0, 0, (-n) % 8)))
    else:
        output = torch.matmul(probability, value)
    output = output.transpose(1, 2).contiguous()
    return output, probability


def attention_native(*args, **kwargs):
    return attention(*args, **kwargs, native=True)


def attention_exact_backward(*args, **kwargs):
    return attention(*args, **kwargs, exact_backward=True)


def attention_exact(*args, **kwargs):
    return attention(*args, **kwargs, exact=True)


def attention_padded_gemm(*args, **kwargs):
    return attention(*args, **kwargs, exact=True, padded_gemm=True)


def attention_recompute(*args, **kwargs):
    return attention(*args, **kwargs, recompute=True)


def install(native=False, exact_backward=False, exact=False, padded_gemm=False, recompute=False, window=False, window_score=False, window_score_4090=False, window_vjp_4090=False, window_dp_4090=False, window_av_4090=False, window_dq_4090=False, window_pointer_av_4090=False):
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    original = gemma.eager_attention_forward
    if window_pointer_av_4090:
        from window_attention import attention_window_pointer_av_4090
        gemma.eager_attention_forward = attention_window_pointer_av_4090
    elif window_dq_4090:
        from window_attention import attention_window_dq_4090
        gemma.eager_attention_forward = attention_window_dq_4090
    elif window_av_4090:
        from window_attention import attention_window_av_4090
        gemma.eager_attention_forward = attention_window_av_4090
    elif window_dp_4090:
        from window_attention import attention_window_dp_4090
        gemma.eager_attention_forward = attention_window_dp_4090
    elif window_vjp_4090:
        from window_attention import attention_window_vjp_4090
        gemma.eager_attention_forward = attention_window_vjp_4090
    elif window_score_4090:
        from window_attention import attention_window_score_4090
        gemma.eager_attention_forward = attention_window_score_4090
    elif window_score:
        from window_attention import attention_window_score
        gemma.eager_attention_forward = attention_window_score
    elif window:
        from window_attention import attention_window
        gemma.eager_attention_forward = attention_window
    else:
        gemma.eager_attention_forward = attention_recompute if recompute else attention_padded_gemm if padded_gemm else attention_exact if exact else attention_exact_backward if exact_backward else attention_native if native else attention
    return lambda: setattr(gemma, "eager_attention_forward", original)
