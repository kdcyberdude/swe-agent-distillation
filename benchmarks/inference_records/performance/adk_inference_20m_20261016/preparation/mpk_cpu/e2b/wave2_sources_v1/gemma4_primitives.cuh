// SPDX-License-Identifier: Apache-2.0
// Candidate MPK worker callbacks: no __global__ launch or host fallback.
#pragma once
#include "tasks/common/common_header.cuh"

namespace kernel {
// All128 worker threads participate. One row per task. No persistent state or
// scheduler barrier is modified; the scheduler supplies inter-task dependencies.
template <typename T, int WIDTH, bool WEIGHTED>
__device__ __forceinline__ void gemma4_rmsnorm_task_impl(
    void const *input_ptr, void const *weight_ptr, void *output_ptr) {
  static_assert(WIDTH > 0 && WIDTH % 128 == 0);
  static_assert(NUM_THREADS == 128);
  extern __shared__ char smem[];
  float *partial = reinterpret_cast<float *>(smem);
  T const *x = static_cast<T const *>(input_ptr);
  T const *w = static_cast<T const *>(weight_ptr);
  T *y = static_cast<T *>(output_ptr);
  float sum = 0.0f;
  for (int i = threadIdx.x; i < WIDTH; i += 128) {
    float v = static_cast<float>(x[i]);
    // Keep FP32 multiply and addition boundaries explicit (no FMA contraction).
    sum = __fadd_rn(sum, __fmul_rn(v, v));
  }
  for (int delta = 16; delta; delta >>= 1)
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, delta));
  if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = __fadd_rn(__fadd_rn(partial[0], partial[1]),
                          __fadd_rn(partial[2], partial[3]));
    partial[0] = rsqrtf(__fadd_rn(__fdiv_rn(total, float(WIDTH)), 1e-6f));
  }
  __syncthreads();
  float inverse_rms = partial[0];
  for (int i = threadIdx.x; i < WIDTH; i += 128) {
    // Native ordinary RMSNorm: normalizeFP32 -> BF16 -> learnedBF16 multiply.
    // No weight+1 and no combined normalization/weight multiplication.
    T normalized = T(__fmul_rn(static_cast<float>(x[i]), inverse_rms));
    if constexpr (WEIGHTED)
      y[i] = T(__fmul_rn(static_cast<float>(normalized), static_cast<float>(w[i])));
    else
      y[i] = normalized;
  }
  __syncthreads();
}

// cos_sin contains the ORIGINAL native BF16 cache [max_position, HEAD_DIM].
// FirstHEAD_DIM/2 entries arecos; remaining half aresin. Fullproportional cache
// contains64 activepairs then192identitypairs forD512, preserving NeoX pairing.
// Position is a device int64 scalar. Q/K input and output MUST NOT alias.
template <typename T, int HEADS, int HEAD_DIM>
__device__ __forceinline__ void gemma4_rope_task_impl(
    void const *input_ptr, void const *cos_sin_ptr, void const *position_ptr,
    void *output_ptr) {
  static_assert(NUM_THREADS == 128);
  static_assert(HEADS > 0 && (HEAD_DIM == 256 || HEAD_DIM == 512));
  T const *x = static_cast<T const *>(input_ptr);
  T const *cache = static_cast<T const *>(cos_sin_ptr);
  T *y = static_cast<T *>(output_ptr);
  int64_t position = *static_cast<int64_t const *>(position_ptr);
  assert(position >= 0 && position < 32768);
  T const *cosine = cache + position * HEAD_DIM;
  T const *sine = cosine + HEAD_DIM / 2;
  for (int i = threadIdx.x; i < HEADS * HEAD_DIM / 2; i += 128) {
    int head = i / (HEAD_DIM / 2), pair = i % (HEAD_DIM / 2);
    int left = head * HEAD_DIM + pair, right = left + HEAD_DIM / 2;
    float a = static_cast<float>(x[left]), b = static_cast<float>(x[right]);
    float c = static_cast<float>(cosine[pair]), s = static_cast<float>(sine[pair]);
    y[left] = T(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
    y[right] = T(__fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s)));
  }
  __syncthreads();
}
} // namespace kernel
