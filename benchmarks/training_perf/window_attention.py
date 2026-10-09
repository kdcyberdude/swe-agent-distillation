"""Experimental tiled 512-token local attention, preserving BF16 boundaries."""
import torch
from torch.nn.functional import pad


def validate(module, query, key, value, attention_mask, scaling, dropout, softcap):
    if (dropout or softcap is not None or scaling != 1. or module.sliding_window != 512
            or query.dtype != torch.bfloat16 or query.shape[0] != 1
            or query.shape[1] != 8 or query.shape[-1] != 256
            or key.shape != value.shape or key.shape[:2] != (1, 1)
            or key.shape[-2:] != query.shape[-2:]):
        raise ValueError("Window candidate requires the original full-sequence E2B local attention")
    tokens = query.shape[-2]
    if (attention_mask is None or attention_mask.shape != (1, 1, tokens, tokens)
            or attention_mask.dtype != torch.bfloat16):
        raise ValueError("Window candidate requires the original shared-head BF16 window mask")


def packed(query, key, value, attention_mask, width):
    tokens = query.shape[-2]
    tile = 64
    tail = (-tokens) % tile
    blocks = (tokens + tail) // tile
    queries = pad(query, (0, 0, 0, tail)).reshape(1, 8, blocks, tile, 256)
    # Left-pad to align keys to each query tile. Overlap is a view; matmul
    # materializes its broadcast inputs. Native unfold VJP sums overlap.
    keys = pad(key, (0, 0, 512, tail + width - 576)).unfold(-2, width, tile)
    values = pad(value, (0, 0, 512, tail + width - 576)).unfold(-2, width, tile).transpose(-1, -2)
    scores = torch.matmul(queries, keys)
    origin = torch.arange(blocks, device=query.device)[:, None] * tile
    qindex = origin + torch.arange(tile, device=query.device)[None, :]
    kindex = origin - 512 + torch.arange(width, device=query.device)[None, :]
    mask = attention_mask[0, 0, qindex.clamp_max(tokens - 1)[:, :, None],
                          kindex.clamp(0, tokens - 1)[:, None, :]]
    valid = ((kindex[:, None, :] >= 0) & (kindex[:, None, :] < tokens)
             & (kindex[:, None, :] <= qindex[:, :, None])
             & (kindex[:, None, :] > qindex[:, :, None] - 512))
    mask = mask.masked_fill(~valid, torch.finfo(torch.bfloat16).min)
    return scores, values, mask, tail


def packed_gradient(gradient, value):
    tokens = gradient.shape[-2]
    tail = (-tokens) % 64
    blocks = (tokens + tail) // 64
    rows = pad(gradient, (0, 0, 0, tail)).reshape(1, 8, blocks, 64, 256)
    values = pad(value, (0, 0, 512, tail + 1)).unfold(-2, 577, 64)
    return torch.matmul(rows, values)


def attention_window(module, query, key, value, attention_mask, *, scaling,
                     dropout=0., softcap=None, **kwargs):
    if not module.is_sliding:
        from fused_softmax import attention_recompute
        return attention_recompute(module, query, key, value, attention_mask,
                                   scaling=scaling, dropout=dropout, softcap=softcap, **kwargs)
    validate(module, query, key, value, attention_mask, scaling, dropout, softcap)
    tokens = query.shape[-2]
    scores, values, mask, tail = packed(query, key, value, attention_mask, 576)
    # Preserve the original BF16 score + mask and probability casts.
    probability = torch.softmax((scores + mask).float(), dim=-1).to(torch.bfloat16)
    output = torch.matmul(probability, values)
    output = output.reshape(1, 8, tokens + tail, 256)[:, :, :tokens]
    return output.transpose(1, 2).contiguous(), None


class WindowForward(torch.autograd.Function):
    """Packed forward candidate with the original full-matrix VJP."""
    @staticmethod
    def forward(ctx, query, key, value, mask):
        return WindowForward.compute(ctx, query, key, value, mask, dense_output=False)

    @staticmethod
    def compute(ctx, query, key, value, mask, dense_output):
        from window_softmax import extension
        tokens = query.shape[-2]
        if not 7168 < tokens <= 8192:
            raise ValueError("Full-index packed row candidate is limited to qualified 7–8k rows")
        # Odd width keeps the original unaligned BF16 GEMM path as a candidate
        # for matching arithmetic; full-model qualification remains required.
        scores, values, mask, tail = packed(query, key, value, mask, 577)
        probability32, probability16 = extension().forward(scores.contiguous(), mask.contiguous(), tokens)
        if getattr(ctx, "pointer_av", False):
            from window_pointer_av import pointer_av
            output = pointer_av(probability32, value, tokens)
            output = output.reshape(1, 8, tokens + tail, 256)[:, :, :tokens]
        elif getattr(ctx, "packed_av", False):
            av_probability, av_values = extension().pack_av(probability32, value, tokens)
            output = torch.matmul(av_probability, av_values)
            output = output.reshape(1, 8, tokens + tail, 256)[:, :, :tokens]
        elif dense_output:
            from transformers.models.gemma4.modeling_gemma4 import repeat_kv
            full_probability16 = extension().unpack_half(probability32, tokens)
            output = torch.matmul(full_probability16, repeat_kv(value, 8))
        else:
            output = torch.matmul(probability16, values)
            output = output.reshape(1, 8, tokens + tail, 256)[:, :, :tokens]
        ctx.save_for_backward(query, key, value, probability32)
        return output.transpose(1, 2).contiguous()

    @staticmethod
    def backward(ctx, gradient):
        from transformers.models.gemma4.modeling_gemma4 import repeat_kv
        from window_softmax import extension
        from softmax_backward import extension as dense_extension
        query, key, value, packed_probability = ctx.saved_tensors
        if getattr(ctx, "packed_vjp", False):
            probability16 = extension().unpack_half(packed_probability, query.shape[-2])
        else:
            probability32, probability16 = extension().unpack(packed_probability, query.shape[-2])
        keys, values = repeat_kv(key, 8), repeat_kv(value, 8)
        gradient = gradient.transpose(1, 2)
        value_gradient = torch.matmul(probability16.transpose(-1, -2), gradient)
        del probability16
        probability_gradient = (packed_gradient(gradient, value) if getattr(ctx, "packed_dp", False)
                                else torch.matmul(gradient, values.transpose(-1, -2)))
        if getattr(ctx, "packed_vjp", False):
            from window_vjp import extension as packed_extension
            if getattr(ctx, "packed_dp", False):
                if getattr(ctx, "packed_dq", False):
                    score_gradient, halo_score_gradient = packed_extension().backward_packed_halo(packed_probability, probability_gradient.contiguous(), query.shape[-2])
                else:
                    score_gradient = packed_extension().backward_packed(packed_probability, probability_gradient.contiguous(), query.shape[-2])
            else:
                score_gradient = packed_extension().backward(packed_probability, probability_gradient.contiguous())
        else:
            score_gradient = dense_extension().backward(probability32, probability_gradient.contiguous())
            del probability32
        del probability_gradient
        if getattr(ctx, "packed_dq", False):
            halo_keys = extension().pack_halo_values(key, query.shape[-2])
            query_gradient = torch.matmul(halo_score_gradient, halo_keys).reshape(1, 8, -1, 256)[:, :, :query.shape[-2]]
            del halo_keys, halo_score_gradient
        else:
            query_gradient = torch.matmul(score_gradient, keys)
        # Mirror autograd's Q.T @ dS then transpose, preserving operand order.
        key_gradient = torch.matmul(query.transpose(-1, -2), score_gradient).transpose(-1, -2)
        key_gradient = key_gradient.reshape(1, 1, 8, *key.shape[-2:]).sum(2)
        value_gradient = value_gradient.reshape(1, 1, 8, *value.shape[-2:]).sum(2)
        return query_gradient, key_gradient, value_gradient, None


class WindowScore(WindowForward):
    @staticmethod
    def forward(ctx, query, key, value, mask):
        return WindowForward.compute(ctx, query, key, value, mask, dense_output=True)


class WindowPackedVJP(WindowScore):
    @staticmethod
    def forward(ctx, query, key, value, mask):
        ctx.packed_vjp = True
        return WindowForward.compute(ctx, query, key, value, mask, dense_output=True)


class WindowPackedDP(WindowScore):
    @staticmethod
    def forward(ctx, query, key, value, mask):
        ctx.packed_vjp = True
        ctx.packed_dp = True
        return WindowForward.compute(ctx, query, key, value, mask, dense_output=True)


class WindowPackedAV(WindowScore):
    @staticmethod
    def forward(ctx, query, key, value, mask):
        ctx.packed_vjp = True
        ctx.packed_dp = True
        ctx.packed_av = True
        return WindowForward.compute(ctx, query, key, value, mask, dense_output=True)


class WindowPackedPointerAV(WindowPackedAV):
    @staticmethod
    def forward(ctx, query, key, value, mask):
        ctx.pointer_av = True
        return WindowPackedAV.forward(ctx, query, key, value, mask)


class WindowPackedDQ(WindowScore):
    @staticmethod
    def forward(ctx, query, key, value, mask):
        ctx.packed_vjp = True
        ctx.packed_dp = True
        ctx.packed_av = True
        ctx.packed_dq = True
        return WindowForward.compute(ctx, query, key, value, mask, dense_output=True)


def attention_window_forward(module, query, key, value, attention_mask, *, scaling,
                             dropout=0., softcap=None, **kwargs):
    if not module.is_sliding:
        from fused_softmax import attention_recompute
        return attention_recompute(module, query, key, value, attention_mask,
                                   scaling=scaling, dropout=dropout, softcap=softcap, **kwargs)
    validate(module, query, key, value, attention_mask, scaling, dropout, softcap)
    return WindowForward.apply(query, key, value, attention_mask), None


def attention_window_score(module, query, key, value, attention_mask, *, scaling,
                           dropout=0., softcap=None, **kwargs):
    if not module.is_sliding:
        from fused_softmax import attention_recompute
        return attention_recompute(module, query, key, value, attention_mask,
                                   scaling=scaling, dropout=dropout, softcap=softcap, **kwargs)
    validate(module, query, key, value, attention_mask, scaling, dropout, softcap)
    return WindowScore.apply(query, key, value, attention_mask), None


def attention_window_score_4090(module, query, key, value, attention_mask, **kwargs):
    # Packed QK changed arithmetic on SM120 in the real-input probe. Keep the
    # qualified dense path there while testing SM89 against the full SFT gate.
    if torch.cuda.get_device_capability(query.device) != (8, 9):
        from fused_softmax import attention_recompute
        return attention_recompute(module, query, key, value, attention_mask, **kwargs)
    return attention_window_score(module, query, key, value, attention_mask, **kwargs)


def attention_window_vjp_4090(module, query, key, value, attention_mask, *, scaling,
                            dropout=0., softcap=None, **kwargs):
    if not module.is_sliding or torch.cuda.get_device_capability(query.device) != (8, 9):
        from fused_softmax import attention_recompute
        return attention_recompute(module, query, key, value, attention_mask,
                                   scaling=scaling, dropout=dropout, softcap=softcap, **kwargs)
    validate(module, query, key, value, attention_mask, scaling, dropout, softcap)
    return WindowPackedVJP.apply(query, key, value, attention_mask), None


def attention_window_dp_4090(module, query, key, value, attention_mask, *, scaling,
                           dropout=0., softcap=None, **kwargs):
    if not module.is_sliding or torch.cuda.get_device_capability(query.device) != (8, 9):
        from fused_softmax import attention_recompute
        return attention_recompute(module, query, key, value, attention_mask,
                                   scaling=scaling, dropout=dropout, softcap=softcap, **kwargs)
    validate(module, query, key, value, attention_mask, scaling, dropout, softcap)
    return WindowPackedDP.apply(query, key, value, attention_mask), None


def attention_window_av_4090(module, query, key, value, attention_mask, *, scaling,
                           dropout=0., softcap=None, **kwargs):
    if not module.is_sliding or torch.cuda.get_device_capability(query.device) != (8, 9):
        from fused_softmax import attention_recompute
        return attention_recompute(module, query, key, value, attention_mask,
                                   scaling=scaling, dropout=dropout, softcap=softcap, **kwargs)
    validate(module, query, key, value, attention_mask, scaling, dropout, softcap)
    return WindowPackedAV.apply(query, key, value, attention_mask), None


def attention_window_pointer_av_4090(module, query, key, value, attention_mask, *, scaling,
                                   dropout=0., softcap=None, **kwargs):
    if not module.is_sliding or torch.cuda.get_device_capability(query.device) != (8, 9):
        from fused_softmax import attention_recompute
        return attention_recompute(module, query, key, value, attention_mask,
                                   scaling=scaling, dropout=dropout, softcap=softcap, **kwargs)
    validate(module, query, key, value, attention_mask, scaling, dropout, softcap)
    return WindowPackedPointerAV.apply(query, key, value, attention_mask), None


def attention_window_dq_4090(module, query, key, value, attention_mask, *, scaling,
                           dropout=0., softcap=None, **kwargs):
    if not module.is_sliding or torch.cuda.get_device_capability(query.device) != (8, 9):
        from fused_softmax import attention_recompute
        return attention_recompute(module, query, key, value, attention_mask,
                                   scaling=scaling, dropout=dropout, softcap=softcap, **kwargs)
    validate(module, query, key, value, attention_mask, scaling, dropout, softcap)
    return WindowPackedDQ.apply(query, key, value, attention_mask), None
