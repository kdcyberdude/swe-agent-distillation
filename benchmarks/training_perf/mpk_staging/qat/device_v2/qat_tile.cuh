// Development Task126 tile: original checkpoint-packed INT4, BF16 scales.
// No whole-layer equivalence or runtime/quality qualification is implied.
#pragma once
#include <cuda_bf16.h>
#include <cstdint>
#include "marlin_mma.h"  // Exact native ced6857afa0e helper; pinned separately.

namespace gemma31b_qat_v2 {
static constexpr vllm::ScalarTypeId BF16_ID = vllm::kBFloat16.id();
using Native = marlin::MarlinScalarType<BF16_ID>;

// Native grouped QAT stages INT4->BF16, BF16 scale multiply, then BF16xBF16
// tensor-core MMA with FP32 accumulators. Packed words here are original CT
// [N,K/8], not the native Marlin-repacked physical layout.
__device__ __forceinline__ nv_bfloat162 scaled_pair(
    const int32_t* packed, const nv_bfloat16* scales, int n, int k) {
  const uint32_t word = static_cast<uint32_t>(packed[n * 16 + k / 8]);
  const int a = static_cast<int>((word >> (4 * (k % 8))) & 15u) - 8;
  const int b = static_cast<int>((word >> (4 * ((k + 1) % 8))) & 15u) - 8;
  const nv_bfloat162 q = Native::nums2num2(
      __float2bfloat16_rn(static_cast<float>(a)),
      __float2bfloat16_rn(static_cast<float>(b)));
  return __hmul2(q, Native::num2num2(scales[n * 4 + k / 32]));
}

// Exactly one active BF16 row, 64 output columns, 128 original K coordinates.
// Four warps, no global/CTA barrier, no host launch, no dense weight allocation.
// All output columns accumulate eight consecutive native m16n8k16 operations.
__device__ __forceinline__ void tile_m1_n64_k128(
    const nv_bfloat16* activation, const int32_t* packed,
    const nv_bfloat16* scales, nv_bfloat16* output) {
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (warp >= 4) return;
  const int group = lane / 4;
  const int pair = lane % 4;
  const nv_bfloat162 zero = Native::num2num2(__float2bfloat16_rn(0.f));
  #pragma unroll
  for (int subtile = 0; subtile < 2; ++subtile) {
    Native::FragC c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) c[i] = 0.f;
    #pragma unroll
    for (int block_k = 0; block_k < 8; ++block_k) {
      const int k = block_k * 16 + pair * 2;
      Native::FragA a;
      a[0] = group == 0 ? Native::nums2num2(activation[k], activation[k + 1]) : zero;
      a[1] = zero;
      a[2] = group == 0 ? Native::nums2num2(activation[k + 8], activation[k + 9]) : zero;
      a[3] = zero;
      const int n = warp * 16 + subtile * 8 + group;
      Native::FragB b;
      b[0] = scaled_pair(packed, scales, n, k);
      b[1] = scaled_pair(packed, scales, n, k + 8);
      marlin::mma<BF16_ID, false, 16>(a, b, c);
    }
    if (group == 0) {
      const int n = warp * 16 + subtile * 8 + pair * 2;
      output[n] = __float2bfloat16_rn(c[0]);
      output[n + 1] = __float2bfloat16_rn(c[1]);
    }
  }
}
}  // namespace gemma31b_qat_v2
