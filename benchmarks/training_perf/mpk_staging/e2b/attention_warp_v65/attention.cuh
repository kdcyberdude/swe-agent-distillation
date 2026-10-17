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
// Each lane reproduces four original128-thread partials. Stages64 and32
// become local additions, followed by the identical warp0 stages16..1.
template<int D>
__device__ __forceinline__ float dot128_same_tree(type::bfloat16_t const* q,type::bfloat16_t const* k) {
  int const lane=threadIdx.x%32;
  float parts[4]={};
  for (int j=0;j<4;++j)
    for (int d=lane+32*j;d<D;d+=128) parts[j]+=float(q[d])*float(k[d]);
  float total=(parts[0]+parts[2])+(parts[1]+parts[3]);
  for (int n=16;n;n/=2) total+=__shfl_down_sync(0xffffffff,total,n);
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
  int const lane=tid%32,warp=tid/32;
  __shared__ float partial_max[4];
  __shared__ float max_score;
  __shared__ float denominator;
  __shared__ float probabilities[4];
  float local_max=-INFINITY;
  for (int64_t t=first+warp;t<=p;t+=4) {
    float score=dot128_same_tree<D>(q,k+(t*NK+kv_head)*D);
    if (lane==0) local_max=fmaxf(local_max,score);
  }
  if (lane==0) partial_max[warp]=local_max;
  __syncthreads();
  if (tid==0) {
    max_score=fmaxf(fmaxf(partial_max[0],partial_max[1]),fmaxf(partial_max[2],partial_max[3]));
    denominator=0.0f;
  }
  __syncthreads();
  float accumulator[D/128]={};
  for (int64_t base=first;base<=p;base+=4) {
    int64_t t=base+warp;
    float probability=0.0f;
    if (t<=p) {
      float score=dot128_same_tree<D>(q,k+(t*NK+kv_head)*D);
      if (lane==0) probability=expf(score-max_score);
    }
    if (lane==0) probabilities[warp]=probability;
    __syncthreads();
    // Preserve the original scalar denominator and every value accumulation's
    // ascending-position FP32 order; only the dot products run concurrently.
    for (int i=0;i<4 && base+i<=p;++i) {
      float weight=probabilities[i];
      if (tid==0) denominator+=weight;
      for (int j=0;j<D/128;++j) {
        int const d=tid+j*128;
        accumulator[j]+=float(type::bfloat16_t(weight))*float(v[((base+i)*NK+kv_head)*D+d]);
      }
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
