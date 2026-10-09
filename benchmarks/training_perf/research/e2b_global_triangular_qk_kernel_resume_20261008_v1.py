"""Standalone global D512 QK; every dense tile is written, future tiles are zero."""
import triton
import triton.language as tl


@triton.jit
def triangular_qk(Q, K, Y, N: tl.constexpr, QH: tl.constexpr, QM: tl.constexpr,
                  QD: tl.constexpr, KN: tl.constexpr, KD: tl.constexpr,
                  BM: tl.constexpr = 64, BN: tl.constexpr = 64, BK: tl.constexpr = 64):
    pm, pn, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rows = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    if pn > pm:
        result = tl.full((BM, BN), 0., tl.float32)
    else:
        features = tl.arange(0, BK)
        result = tl.full((BM, BN), 0., tl.float32)
        for chunk in range(512 // BK):
            d = chunk * BK + features
            q = tl.load(Q + head * QH + rows[:, None] * QM + d[None, :] * QD,
                        mask=rows[:, None] < N, other=0.)
            k = tl.load(K + cols[None, :] * KN + d[:, None] * KD,
                        mask=cols[None, :] < N, other=0.)
            result = tl.dot(q, k, result)
        result = tl.where(cols[None, :] <= rows[:, None], result, 0.)
    tl.store(Y + head * N * N + rows[:, None] * N + cols[None, :],
             result.to(tl.bfloat16), mask=(rows[:, None] < N) & (cols[None, :] < N))
