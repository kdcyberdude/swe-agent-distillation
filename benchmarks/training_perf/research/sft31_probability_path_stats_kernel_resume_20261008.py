"""Four fixed-key probability-path diagnostic; no training or performance claim.

Original TC online reduction and gV product remain source-inverse exact after
full-score recording and consistent-score injection seams. Runtime bridge
reproduction is mandatory because loaded-score layouts can change compilation.
"""
import torch
import triton as tr
import triton.language as tl
import sft31_centered_tc_kernel_resume_20261008 as original
from sft31_gv_localization_kernel_v2_resume_20261008 import _selected_reduce_parts, _record_split
BM, BK, FD, D, HEADS = (original.BM, original.BK, original.FD, original.D, original.HEADS)
_score_h = original._score_h
_dot_wide_left = original._dot_wide_left
_split3 = original._split3

@tr.jit
def _statistics_score(Q, K, G, C0, C1, C2, M, L, DELTA, SCORE_INPUT, STATISTICS_SCORE, T: tl.constexpr, INJECT_SCORE: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    head = tl.program_id(1)
    maximum = tl.full((BM,), float('-inf'), tl.float32)
    denominator = tl.full((BM,), 0.0, tl.float32)
    numerator = tl.full((BM,), 0.0, tl.float32)
    for block in tl.range(0, tl.cdiv(tl.minimum((tl.program_id(0) + 1) * BM, T), BK), loop_unroll_factor=1):
        keys = block * BK + tl.arange(0, BK)
        score, h = _score_h(Q, K, G, C0, C1, C2, rows, keys, head, T)
        tl.store(STATISTICS_SCORE + head * T * T + rows[:, None] * T + keys[None, :], score, (rows[:, None] < T) & (keys[None, :] < T))
        if INJECT_SCORE:
            score = tl.load(SCORE_INPUT + head * T * T + rows[:, None] * T + keys[None, :], (rows[:, None] < T) & (keys[None, :] < T), 0.0)
        allowed = (rows[:, None] < T) & (keys[None, :] < T) & (keys[None, :] <= rows[:, None])
        score = tl.where(allowed, score, float('-inf'))
        current = tl.where(rows < T, tl.maximum(maximum, tl.max(score, 1)), 0.0)
        alpha = tl.exp(maximum - current)
        weights = tl.where(allowed, tl.exp(score - current[:, None]), 0.0)
        denominator = denominator * alpha + tl.sum(weights, 1)
        numerator = numerator * alpha + tl.sum(weights * h, 1)
        maximum = current
    offsets = head * T + rows
    tl.store(M + offsets, maximum, rows < T)
    tl.store(L + offsets, denominator, rows < T)
    tl.store(DELTA + offsets, numerator / denominator, rows < T)

@tr.jit
def _gradient_selected_score(Q, K, G, C0, C1, C2, M, L, DELTA, GQ, PK, PV, EXTERNAL_P, RECORDED_P, RECORDED_SCORE, TARGETS, SCORE_INPUT, FULL_SCORE, T: tl.constexpr, NB: tl.constexpr, NT: tl.constexpr, INJECT: tl.constexpr, INJECT_SCORE: tl.constexpr):
    block_q = tl.program_id(0)
    rows = block_q * BM + tl.arange(0, BM)
    head = tl.program_id(1)
    m = tl.load(M + head * T + rows, rows < T, 0.0)
    l = tl.load(L + head * T + rows, rows < T, 1.0)
    delta = tl.load(DELTA + head * T + rows, rows < T, 0.0)
    all_features = tl.arange(0, D)
    gq = tl.full((BM, D), 0.0, tl.float32)
    for block in tl.range(0, tl.cdiv(tl.minimum((block_q + 1) * BM, T), BK), loop_unroll_factor=1):
        keys = block * BK + tl.arange(0, BK)
        slots = tl.full((BK,), -1, tl.int32)
        for target in tl.range(0, NT, loop_unroll_factor=1):
            slots = tl.where(keys == tl.load(TARGETS + target), target, slots)
        score, h = _score_h(Q, K, G, C0, C1, C2, rows, keys, head, T)
        if INJECT_SCORE:
            score = tl.load(SCORE_INPUT + head * T * T + rows[:, None] * T + keys[None, :], (rows[:, None] < T) & (keys[None, :] < T), 0.0)
        score_offsets = head * T * NT + rows[:, None] * NT + slots[None, :]
        tl.store(RECORDED_SCORE + score_offsets, score, (rows[:, None] < T) & (slots[None, :] >= 0))
        tl.store(FULL_SCORE + head * T * T + rows[:, None] * T + keys[None, :], score, (rows[:, None] < T) & (keys[None, :] < T))
        allowed = (rows[:, None] < T) & (keys[None, :] < T) & (keys[None, :] <= rows[:, None])
        probability = tl.where(allowed, tl.exp(score - m[:, None]) / l[:, None], 0.0)
        p_offsets = head * T * T + rows[:, None] * T + keys[None, :]
        if INJECT:
            probability = tl.load(EXTERNAL_P + p_offsets, (rows[:, None] < T) & (keys[None, :] < T), 0.0)
        tl.store(RECORDED_P + p_offsets, probability, (rows[:, None] < T) & (keys[None, :] < T))
        ds = probability * (h - delta[:, None])
        kfull = tl.load(K + keys[:, None] * D + all_features[None, :], keys[:, None] < T, 0)
        gq = _dot_wide_left(ds, kfull, gq)
        for f in tl.range(0, D // FD, loop_unroll_factor=1):
            features = f * FD + tl.arange(0, FD)
            q = tl.load(Q + head * T * D + rows[:, None] * D + features[None, :], rows[:, None] < T, 0)
            g = tl.load(G + head * T * D + rows[:, None] * D + features[None, :], rows[:, None] < T, 0)
            dk = _dot_wide_left(tl.trans(ds), q, tl.full((BK, FD), 0.0, tl.float32))
            dv = _dot_wide_left(tl.trans(probability), g, tl.full((BK, FD), 0.0, tl.float32))
            offsets = (head * NB + block_q) * NT * D + slots[:, None] * D + features[None, :]
            tl.store(PK + offsets, dk, slots[:, None] >= 0)
            tl.store(PV + offsets, dv, slots[:, None] >= 0)
    tl.store(GQ + head * T * D + rows[:, None] * D + all_features[None, :], gq, rows[:, None] < T)

def backward_selected(query, key, value, incoming, target_keys, external_probability=None, score_input=None):
    t = query.shape[1]
    nt = len(target_keys)
    assert query.shape == incoming.shape == (4, 2047, 512) and key.shape == value.shape == (2047, 512)
    assert target_keys == [0, 568, 996, 2046]
    assert all((x.is_cuda and x.device == query.device and (x.dtype == torch.bfloat16) for x in (query, key, value, incoming)))
    q, k, v, g = [x.contiguous() for x in (query, key, value, incoming)]
    centered = [torch.empty_like(v) for _ in range(3)]
    statistics = [torch.empty((HEADS, t), dtype=torch.float32, device=q.device) for _ in range(3)]
    blocks = tr.cdiv(t, 32)
    parts = [torch.zeros((HEADS, blocks, nt, 512), dtype=torch.float32, device=q.device) for _ in range(2)]
    gq = torch.empty_like(q)
    outputs = [torch.empty((HEADS, nt, 512), dtype=torch.float32, device=q.device) for _ in range(2)]
    probability = torch.zeros((HEADS, t, t), dtype=torch.float32, device=q.device)
    full_scores = torch.zeros((HEADS, t, t), dtype=torch.float32, device=q.device)
    statistics_scores = torch.zeros_like(full_scores)
    if score_input is not None:
        assert score_input.shape == (HEADS, t, t) and score_input.dtype == torch.float32 and (score_input.device == q.device) and score_input.is_contiguous()
    score_input_tensor = full_scores if score_input is None else score_input
    scores = torch.zeros((HEADS, t, nt), dtype=torch.float32, device=q.device)
    components = [torch.empty((HEADS, t, nt), dtype=torch.bfloat16, device=q.device) for _ in range(3)]
    targets = torch.tensor(target_keys, dtype=torch.int32, device=q.device)
    if external_probability is not None:
        assert external_probability.shape == (HEADS, t, t) and external_probability.dtype == torch.float32
        assert external_probability.device == q.device and external_probability.is_contiguous()
    external = probability if external_probability is None else external_probability
    compiled = [original._center_pack[tr.cdiv(t * 512, 256),](v, *centered, t, 256, num_warps=4, num_stages=1)]
    compiled.append(_statistics_score[blocks, HEADS](q, k, g, *centered, *statistics, score_input_tensor, statistics_scores, t, score_input is not None, num_warps=8, num_stages=1))
    compiled.append(_gradient_selected_score[blocks, HEADS](q, k, g, *centered, *statistics, gq, *parts, external, probability, scores, targets, score_input_tensor, full_scores, t, blocks, nt, external_probability is not None, score_input is not None, num_warps=8, num_stages=1))
    compiled.append(_selected_reduce_parts[tr.cdiv(nt * 512, 256), HEADS](*parts, *outputs, nt, blocks, 256, num_warps=4))
    compiled.append(_record_split[tr.cdiv(HEADS * t * nt, 256),](probability, targets, *components, t, nt, 256, num_warps=4))
    return dict(gV_selected=outputs[1], gV_tile_partials=parts[1], probability=probability, scores_selected=scores, probability_components=components, statistics=statistics, compiled=compiled, private_parts_bytes=sum((x.numel() * x.element_size() for x in parts)), probability_bytes=probability.numel() * probability.element_size(), gQ_and_gK_unqualified=True, full_scores=full_scores, statistics_scores=statistics_scores)
