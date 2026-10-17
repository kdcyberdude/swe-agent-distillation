#pragma once
#include <cassert>
#include <cmath>
#include <cstdint>
#include "tasks/common/bfloat16.h"

// One persistent task per Q head. Original E2B: eight Q heads / one KV head.
// Cache is a contiguous offline import, not a vLLM paged-cache reinterpretation.
// Only the separate owner task writes KV. This callback takes const cache pointers.
// FP32 reduction/order differs from native FlashAttention: numerical qualification
// and exact generation gates remain mandatory; this is not a proven fast path.
namespace gemma4_mpk {
// Same FP32 binary tree as the original128-thread shared-memory reduction.
// Cross-warp stages64 and32 retain their order; the last five stages stay
// within warp0 and use full-mask shuffles. Callers retain their final barrier.
__device__ __forceinline__ float sum128(float value,float* dot) {
  int const tid=threadIdx.x;
  dot[tid]=value;
  __syncthreads();
  if (tid<64) dot[tid]+=dot[tid+64];
  __syncthreads();
  float total=0.0f;
  if (tid<32) {
    total=dot[tid]+dot[tid+32];
    for (int n=16;n;n/=2) total+=__shfl_down_sync(0xffffffff,total,n);
  }
  return total;
}
template<int D, int WINDOW, int NQ=8, int NK=1>
__device__ __forceinline__ void decode_attention(
    void const* query, void const* keys, void const* values,
    int64_t const* position, void* output, int query_head) {
  static_assert(D == 256 || D == 512);
  static_assert((D == 256 && WINDOW == 512) || (D == 512 && WINDOW == 0));
  static_assert(NQ == 8 && NK == 1);
  if (!(blockDim.x==128 && blockDim.y==1 && blockDim.z==1 && query_head>=0 && query_head<NQ)) {
    asm volatile("trap;" ::: "memory"); return;
  }
  int const tid = threadIdx.x;
  int64_t const p = *position;
  if (!(p>=0 && p<32768)) { asm volatile("trap;" ::: "memory"); return; }
  int64_t const first = WINDOW ? (p >= WINDOW ? p-WINDOW+1 : 0) : 0;
  int const kv_head = query_head / (NQ/NK);
  auto const* q = static_cast<type::bfloat16_t const*>(query) + query_head*D;
  auto const* k = static_cast<type::bfloat16_t const*>(keys);
  auto const* v = static_cast<type::bfloat16_t const*>(values);
  auto* out = static_cast<type::bfloat16_t*>(output) + query_head*D;
  __shared__ float dot[128];
  __shared__ float max_score;
  __shared__ float denominator;
  __shared__ float probability;
  if (tid == 0) { max_score = -INFINITY; denominator = 0.0f; }
  __syncthreads();
  // Pass 1: maximum of represented-input FP32 dot products, scale exactly1.
  for (int64_t t = first; t <= p; ++t) {
    float sum = 0.0f;
    for (int d=tid; d<D; d+=128)
      sum += float(q[d]) * float(k[(t*NK+kv_head)*D+d]);
    float const total=sum128(sum,dot);
    if (tid==0) max_score=fmaxf(max_score,total);
    __syncthreads();
  }
  float accumulator[D/128] = {};
  // Pass 2: stable softmax and FP32 value accumulation; one final BF16 cast.
  for (int64_t t = first; t <= p; ++t) {
    float sum=0.0f;
    for (int d=tid; d<D; d+=128)
      sum += float(q[d]) * float(k[(t*NK+kv_head)*D+d]);
    float const total=sum128(sum,dot);
    if (tid==0) {
      probability=expf(total-max_score);
      denominator+=probability;
    }
    __syncthreads();
    for (int j=0;j<D/128;++j) {
      int const d=tid+j*128;
      accumulator[j]+=float(type::bfloat16_t(probability))*float(v[(t*NK+kv_head)*D+d]);
    }
    __syncthreads();
  }
  for (int j=0;j<D/128;++j)
    out[tid+j*128]=type::bfloat16_t(accumulator[j]/denominator);
  __syncthreads();
}

// Explicit separate owner write. Shared reader layers never call this callback.
template<int D>
__device__ __forceinline__ void owner_store(
    void const* key, void const* value, int64_t const* position,
    void* keys, void* values) {
  static_assert(D==256 || D==512);
  if (!(blockDim.x==128 && blockDim.y==1 && blockDim.z==1)) {
    asm volatile("trap;" ::: "memory"); return;
  }
  int64_t const p=*position;
  if (!(p>=0 && p<32768)) { asm volatile("trap;" ::: "memory"); return; }
  auto const* src_k=static_cast<type::bfloat16_t const*>(key);
  auto const* src_v=static_cast<type::bfloat16_t const*>(value);
  auto* dst_k=static_cast<type::bfloat16_t*>(keys)+p*D;
  auto* dst_v=static_cast<type::bfloat16_t*>(values)+p*D;
  for (int d=threadIdx.x;d<D;d+=blockDim.x) {
    dst_k[d]=src_k[d]; dst_v[d]=src_v[d];
  }
  __syncthreads();
}
}
