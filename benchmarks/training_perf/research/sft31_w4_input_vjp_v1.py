"""Unmeasured prototype: original-axis int4/BF16 scales → BF16 weights → FP32 dot."""
import triton
import triton.language as tl


@triton.jit
def _decode_weight(Q, S, W, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n, k = index // K, index % K
    packed = tl.load(Q + n * (K // 8) + k // 8, index < N * K, other=0)
    signed = ((packed >> ((k % 8) * 4)) & 15) - 8
    scale = tl.load(S + n * (K // 32) + k // 32, index < N * K, other=0).to(tl.float32)
    value = tl.cast(signed.to(tl.float32) * scale, tl.bfloat16, fp_downcast_rounding='rtne')
    tl.store(W + index, value, index < N * K)


@triton.jit
def _input_vjp(G, Q, S, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
               BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    reduction = tl.arange(0, BN)
    accumulator = tl.full((BM, BK), 0, tl.float32)
    for start in range(0, tl.cdiv(N, BN)):
        n = start * BN + reduction
        incoming = tl.load(G + m[:, None] * N + n[None, :],
                           (m[:, None] < M) & (n[None, :] < N), other=0)
        packed = tl.load(Q + n[:, None] * (K // 8) + k[None, :] // 8,
                         (n[:, None] < N) & (k[None, :] < K), other=0)
        signed = ((packed >> ((k[None, :] % 8) * 4)) & 15) - 8
        scale = tl.load(S + n[:, None] * (K // 32) + k[None, :] // 32,
                        (n[:, None] < N) & (k[None, :] < K), other=0).to(tl.float32)
        # Cast each represented weight BEFORE the dot: the loader's BF16 boundary.
        weight = tl.cast(signed.to(tl.float32) * scale, tl.bfloat16,
                         fp_downcast_rounding='rtne')
        accumulator = tl.dot(incoming, weight, accumulator, out_dtype=tl.float32)
    value = tl.cast(accumulator, tl.bfloat16, fp_downcast_rounding='rtne')
    tl.store(C + m[:, None] * K + k[None, :], value,
             (m[:, None] < M) & (k[None, :] < K))


def decode_weight(packed, scales):
    import torch
    n, kp = packed.shape
    k = kp * 8
    assert packed.is_cuda and scales.is_cuda and packed.dtype == torch.int32
    assert scales.dtype == torch.bfloat16 and scales.shape == (n, k // 32)
    assert packed.is_contiguous() and scales.is_contiguous() and k % 32 == 0
    weight = torch.empty((n, k), dtype=torch.bfloat16, device=packed.device)
    _decode_weight[(triton.cdiv(n * k, 1024),)](packed, scales, weight, n, k, 1024)
    return weight


def input_vjp(incoming, packed, scales):
    import torch
    m, n = incoming.shape
    k = packed.shape[1] * 8
    assert incoming.is_cuda and incoming.dtype == torch.bfloat16 and incoming.is_contiguous()
    assert packed.is_cuda and packed.dtype == torch.int32 and packed.shape[0] == n
    assert scales.is_cuda and scales.dtype == torch.bfloat16 and scales.shape == (n, k // 32)
    assert packed.is_contiguous() and scales.is_contiguous() and k % 32 == 0
    assert incoming.device == packed.device == scales.device
    output = torch.empty((m, k), dtype=torch.bfloat16, device=incoming.device)
    _input_vjp[(triton.cdiv(m, 32), triton.cdiv(k, 64))](
        incoming, packed, scales, output, m, n, k, 32, 64, 32,
        num_warps=4, num_stages=2)
    return output
