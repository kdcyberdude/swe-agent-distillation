"""Physical head-grid factories; original inner contraction arithmetic is unchanged."""
_KAHAN_KERNEL = None
_NEUMAIER_KERNEL = None


def kahan_kernel():
    global _KAHAN_KERNEL, triton, tl
    if _KAHAN_KERNEL is not None:
        return _KAHAN_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def contraction(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                    ASH: tl.constexpr, BSH: tl.constexpr, YSH: tl.constexpr,
                    ASM: tl.constexpr, ASK: tl.constexpr, BSK: tl.constexpr, BSN: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, CHUNK: tl.constexpr):
        head = tl.program_id(2)
        A = A + head * ASH
        B = B + head * BSH
        Y = Y + head * YSH
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        reduction = tl.arange(0, BK)
        total = tl.full((BM, BN), 0, tl.float32)
        compensation = tl.full((BM, BN), 0, tl.float32)
        for group in range(tl.cdiv(K, CHUNK)):
            partial = tl.full((BM, BN), 0, tl.float32)
            for offset in tl.static_range(0, CHUNK, BK):
                indices = group * CHUNK + offset + reduction
                a = tl.load(A + rows[:, None] * ASM + indices[None, :] * ASK,
                            (rows[:, None] < M) & (indices[None, :] < K), other=0)
                b = tl.load(B + indices[:, None] * BSK + cols[None, :] * BSN,
                            (indices[:, None] < K) & (cols[None, :] < N), other=0)
                partial = tl.dot(a, b, partial, input_precision='ieee', out_dtype=tl.float32)
            corrected = partial - compensation
            updated = total + corrected
            compensation = (updated - total) - corrected
            total = updated
        tl.store(Y + rows[:, None] * N + cols[None, :], total.to(tl.bfloat16),
                 (rows[:, None] < M) & (cols[None, :] < N))

    _KAHAN_KERNEL = contraction
    return _KAHAN_KERNEL


def neumaier_kernel():
    global _NEUMAIER_KERNEL, triton, tl
    if _NEUMAIER_KERNEL is not None:
        return _NEUMAIER_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def contraction(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                    ASH: tl.constexpr, BSH: tl.constexpr, YSH: tl.constexpr,
                    ASM: tl.constexpr, ASK: tl.constexpr, BSK: tl.constexpr, BSN: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, CHUNK: tl.constexpr, MODE: tl.constexpr):
        head = tl.program_id(2)
        A = A + head * ASH
        B = B + head * BSH
        Y = Y + head * YSH
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        reduction = tl.arange(0, BK)
        total = tl.full((BM, BN), 0, tl.float32)
        compensation = tl.full((BM, BN), 0, tl.float32)
        for group in range(tl.cdiv(K, CHUNK)):
            partial = tl.full((BM, BN), 0, tl.float32)
            for offset in tl.static_range(0, CHUNK, BK):
                indices = group * CHUNK + offset + reduction
                a = tl.load(A + rows[:, None] * ASM + indices[None, :] * ASK,
                            (rows[:, None] < M) & (indices[None, :] < K), other=0)
                b = tl.load(B + indices[:, None] * BSK + cols[None, :] * BSN,
                            (indices[:, None] < K) & (cols[None, :] < N), other=0)
                partial = tl.dot(a, b, partial, input_precision='ieee', out_dtype=tl.float32)
            if MODE == 0:
                corrected = partial - compensation
                updated = total + corrected
                compensation = (updated - total) - corrected
            else:
                updated = total + partial
                error = tl.where(tl.abs(total) >= tl.abs(partial),
                                 (total - updated) + partial, (partial - updated) + total)
                compensation = compensation + error
            total = updated
        if MODE == 1:
            total = total + compensation
        tl.store(Y + rows[:, None] * N + cols[None, :], total.to(tl.bfloat16),
                 (rows[:, None] < M) & (cols[None, :] < N))

    _NEUMAIER_KERNEL = contraction
    return _NEUMAIER_KERNEL
