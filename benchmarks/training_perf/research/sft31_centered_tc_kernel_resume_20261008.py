"""One global GQA group, first-order centered backward; no training registration.

The wide operand is explicitly split into three BF16 residuals. Every dot has
one exact represented BF16 operand and F32 accumulation. Query/head partitions
have private gradient storage; the final reduction uses a fixed serial order.
"""
import torch
import triton as tr
import triton.language as tl

BM, BK, FD, D = tl.constexpr(32), tl.constexpr(32), tl.constexpr(64), tl.constexpr(512)
HEADS = 4


@tr.jit
def _split3(x):
    a = x.to(tl.bfloat16)
    residual = x - a.to(tl.float32)
    b = residual.to(tl.bfloat16)
    c = (residual - b.to(tl.float32)).to(tl.bfloat16)
    return a, b, c


@tr.jit
def _dot_wide_left(x, b, accumulator):
    hi, mid, lo = _split3(x)
    accumulator = tl.dot(lo, b, accumulator, out_dtype=tl.float32)
    accumulator = tl.dot(mid, b, accumulator, out_dtype=tl.float32)
    return tl.dot(hi, b, accumulator, out_dtype=tl.float32)


@tr.jit
def _center_pack(V, C0, C1, C2, T: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(V + i, i < T * D, 0).to(tl.float32)
    pivot = tl.load(V + i % D, i < T * D, 0).to(tl.float32)
    a, b, c = _split3(x - pivot)
    tl.store(C0 + i, a, i < T * D)
    tl.store(C1 + i, b, i < T * D)
    tl.store(C2 + i, c, i < T * D)


@tr.jit
def _score_h(Q, K, G, C0, C1, C2, rows, keys, head, T: tl.constexpr):
    score = tl.full((BM, BK), 0., tl.float32)
    h = tl.full((BM, BK), 0., tl.float32)
    for f in tl.range(0, D // FD, loop_unroll_factor=1):
        cols = f * FD + tl.arange(0, FD)
        q = tl.load(Q + head * T * D + rows[:, None] * D + cols[None, :], rows[:, None] < T, 0)
        k = tl.load(K + keys[:, None] * D + cols[None, :], keys[:, None] < T, 0)
        g = tl.load(G + head * T * D + rows[:, None] * D + cols[None, :], rows[:, None] < T, 0)
        a = tl.load(C0 + keys[:, None] * D + cols[None, :], keys[:, None] < T, 0)
        b = tl.load(C1 + keys[:, None] * D + cols[None, :], keys[:, None] < T, 0)
        c = tl.load(C2 + keys[:, None] * D + cols[None, :], keys[:, None] < T, 0)
        score = tl.dot(q, tl.trans(k), score, out_dtype=tl.float32)
        h = tl.dot(g, tl.trans(c), h, out_dtype=tl.float32)
        h = tl.dot(g, tl.trans(b), h, out_dtype=tl.float32)
        h = tl.dot(g, tl.trans(a), h, out_dtype=tl.float32)
    return score, h


@tr.jit
def _statistics(Q, K, G, C0, C1, C2, M, L, DELTA, T: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    head = tl.program_id(1)
    maximum = tl.full((BM,), float('-inf'), tl.float32)
    denominator = tl.full((BM,), 0., tl.float32)
    numerator = tl.full((BM,), 0., tl.float32)
    for block in tl.range(0, tl.cdiv(tl.minimum((tl.program_id(0) + 1) * BM, T), BK), loop_unroll_factor=1):
        keys = block * BK + tl.arange(0, BK)
        score, h = _score_h(Q, K, G, C0, C1, C2, rows, keys, head, T)
        allowed = (rows[:, None] < T) & (keys[None, :] < T) & (keys[None, :] <= rows[:, None])
        score = tl.where(allowed, score, float('-inf'))
        current = tl.where(rows < T, tl.maximum(maximum, tl.max(score, 1)), 0.)
        alpha = tl.exp(maximum - current)
        weights = tl.where(allowed, tl.exp(score - current[:, None]), 0.)
        denominator = denominator * alpha + tl.sum(weights, 1)
        numerator = numerator * alpha + tl.sum(weights * h, 1)
        maximum = current
    offsets = head * T + rows
    tl.store(M + offsets, maximum, rows < T)
    tl.store(L + offsets, denominator, rows < T)
    tl.store(DELTA + offsets, numerator / denominator, rows < T)


@tr.jit
def _gradient_parts(Q, K, G, C0, C1, C2, M, L, DELTA, GQ, PK, PV, T: tl.constexpr, NB: tl.constexpr):
    block_q = tl.program_id(0)
    rows = block_q * BM + tl.arange(0, BM)
    head = tl.program_id(1)
    m = tl.load(M + head * T + rows, rows < T, 0.)
    l = tl.load(L + head * T + rows, rows < T, 1.)
    delta = tl.load(DELTA + head * T + rows, rows < T, 0.)
    all_features = tl.arange(0, D)
    gq = tl.full((BM, D), 0., tl.float32)
    for block in tl.range(0, tl.cdiv(tl.minimum((block_q + 1) * BM, T), BK), loop_unroll_factor=1):
        keys = block * BK + tl.arange(0, BK)
        score, h = _score_h(Q, K, G, C0, C1, C2, rows, keys, head, T)
        allowed = (rows[:, None] < T) & (keys[None, :] < T) & (keys[None, :] <= rows[:, None])
        probability = tl.where(allowed, tl.exp(score - m[:, None]) / l[:, None], 0.)
        ds = probability * (h - delta[:, None])
        kfull = tl.load(K + keys[:, None] * D + all_features[None, :], keys[:, None] < T, 0)
        gq = _dot_wide_left(ds, kfull, gq)
        for f in tl.range(0, D // FD, loop_unroll_factor=1):
            features = f * FD + tl.arange(0, FD)
            q = tl.load(Q + head * T * D + rows[:, None] * D + features[None, :], rows[:, None] < T, 0)
            g = tl.load(G + head * T * D + rows[:, None] * D + features[None, :], rows[:, None] < T, 0)
            dk = _dot_wide_left(tl.trans(ds), q, tl.full((BK, FD), 0., tl.float32))
            dv = _dot_wide_left(tl.trans(probability), g, tl.full((BK, FD), 0., tl.float32))
            offsets = (head * NB + block_q) * T * D + keys[:, None] * D + features[None, :]
            tl.store(PK + offsets, dk, keys[:, None] < T)
            tl.store(PV + offsets, dv, keys[:, None] < T)
    tl.store(GQ + head * T * D + rows[:, None] * D + all_features[None, :], gq, rows[:, None] < T)


@tr.jit
def _reduce_parts(PK, PV, GK, GV, T: tl.constexpr, NB: tl.constexpr, BLOCK: tl.constexpr):
    head = tl.program_id(1)
    flat = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dk = tl.full((BLOCK,), 0., tl.float32)
    dv = tl.full((BLOCK,), 0., tl.float32)
    for block in tl.range(0, NB, loop_unroll_factor=1):
        offset = (head * NB + block) * T * D + flat
        dk += tl.load(PK + offset, flat < T * D, 0.)
        dv += tl.load(PV + offset, flat < T * D, 0.)
    tl.store(GK + head * T * D + flat, dk, flat < T * D)
    tl.store(GV + head * T * D + flat, dv, flat < T * D)


def backward_group(query, key, value, incoming):
    """Four heads share one KV head; every packing/allocation belongs to API cost."""
    assert query.shape == incoming.shape and query.shape[0] == HEADS and query.shape[2] == D.value
    t = query.shape[1]
    assert t > 0 and key.shape == value.shape == (t, D.value)
    assert all(x.is_cuda and x.device == query.device and x.dtype == torch.bfloat16
               for x in (query, key, value, incoming))
    q, k, v, g = [x.contiguous() for x in (query, key, value, incoming)]
    centered = [torch.empty_like(v) for _ in range(3)]
    stats = [torch.empty((HEADS, t), dtype=torch.float32, device=q.device) for _ in range(3)]
    blocks = tr.cdiv(t, BM.value)
    shape = (HEADS, blocks, t, D.value)
    # Future-key regions are never visited; initialization is mandatory and costed.
    parts = [torch.zeros(shape, dtype=torch.float32, device=q.device) for _ in range(2)]
    gq = torch.empty_like(q)
    kv = [torch.empty((HEADS, t, D.value), dtype=torch.float32, device=q.device) for _ in range(2)]
    compiled = [_center_pack[(tr.cdiv(t * D.value, 256),)](v, *centered, t, 256, num_warps=4, num_stages=1)]
    compiled.append(_statistics[(blocks, HEADS)](q, k, g, *centered, *stats, t, num_warps=8, num_stages=1))
    compiled.append(_gradient_parts[(blocks, HEADS)](q, k, g, *centered, *stats, gq, *parts, t, blocks,
                                                   num_warps=8, num_stages=1))
    compiled.append(_reduce_parts[(tr.cdiv(t * D.value, 256), HEADS)](*parts, *kv, t, blocks, 256, num_warps=4))
    return (gq, *kv), {'centered_components': centered, 'statistics': stats,
        'compiled': compiled, 'partial_workspace_bytes': sum(x.numel() * x.element_size() for x in parts),
        'packing': [{'original_stride': list(x.stride()), 'packed_stride': list(y.stride()),
                     'copied': x.data_ptr() != y.data_ptr(), 'bytes': y.numel() * y.element_size()}
                    for x, y in zip((query, key, value, incoming), (q, k, v, g))]}
