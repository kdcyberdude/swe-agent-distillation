#pragma once
#include <cmath>
#include <cstdint>
#include "tasks/common/bfloat16.h"
// Persistent128-thread bring-up callbacks. Original BF16 operands and online
// unnormalized-P BF16 boundary are preserved. Scalar QK/PV reduction order and
// CUDA exp differ from native Triton MMA/exp; no bit/numerical qualification.
namespace gemma31b_attention_ring_v12 {
template<int D,int NK>
__device__ __forceinline__ void store(void const* key,void const* value,
    int64_t const* position,void* keys,void* values,int head) {
  static_assert((D==256 && NK==16)||(D==512 && NK==4));
  if(blockDim.x!=128||blockDim.y!=1||blockDim.z!=1||head<0||head>=NK) {asm volatile("trap;":::"memory");return;}
  int64_t p=*position;
  if(p<0||p>=32768){asm volatile("trap;":::"memory");return;}
  constexpr int SLOTS=D==256?1024:32768;
  auto* k=static_cast<type::bfloat16_t*>(keys)+((p%SLOTS)*NK+head)*D;
  auto* v=static_cast<type::bfloat16_t*>(values)+((p%SLOTS)*NK+head)*D;
  auto const* src_k=static_cast<type::bfloat16_t const*>(key);
  auto const* src_v=static_cast<type::bfloat16_t const*>(value);
  for(int d=threadIdx.x;d<D;d+=128){k[d]=src_k[d];v[d]=src_v[d];}
  __threadfence();__syncthreads();
}
template<int D,int NK,int WINDOW>
__device__ __forceinline__ void attend(void const* query,void const* keys,
    void const* values,int64_t const* position,void* output,int head) {
  static_assert((D==256&&NK==16&&WINDOW==1024)||(D==512&&NK==4&&WINDOW==0));
  if(blockDim.x!=128||blockDim.y!=1||blockDim.z!=1||head<0||head>=32){asm volatile("trap;":::"memory");return;}
  int64_t p=*position;
  if(p<0||p>=32768){asm volatile("trap;":::"memory");return;}
  constexpr int SLOTS=WINDOW?1024:32768;
  int const tid=threadIdx.x,kv=head/(32/NK);
  int64_t first=WINDOW?(p>=WINDOW?p-WINDOW+1:0):0;
  auto const* q=static_cast<type::bfloat16_t const*>(query); // already head-sliced
  auto const* k=static_cast<type::bfloat16_t const*>(keys);
  auto const* v=static_cast<type::bfloat16_t const*>(values);
  auto* out=static_cast<type::bfloat16_t*>(output); // already head-sliced
  constexpr int TILE=WINDOW?32:16; // actual _is_gemma3_attention signature also matches31B sliding
  __shared__ float dot[128],scores[TILE],probabilities[TILE],reductions[TILE];
  __shared__ float maximum,denominator,alpha;
  float accumulator[D/128]={};
  if(tid==0){maximum=-INFINITY;denominator=0.f;}
  __syncthreads();
  for(int64_t tile=(first/TILE)*TILE;tile<=p;tile+=TILE){
    for(int s=0;s<TILE;++s){
      int64_t t=tile+s;float sum=0.f;
      if(t>=first&&t<=p)
        for(int d=tid;d<D;d+=128)sum=__fmaf_rn(float(q[d]),float(k[((t%SLOTS)*NK+kv)*D+d]),sum);
      dot[tid]=sum;__syncthreads();
      for(int n=64;n;n/=2){if(tid<n)dot[tid]=__fadd_rn(dot[tid],dot[tid+n]);__syncthreads();}
      if(tid==0)scores[s]=(t>=first&&t<=p)?dot[0]:-INFINITY;
      __syncthreads();
    }
    if(tid<TILE)reductions[tid]=scores[tid];__syncthreads();
    for(int n=TILE/2;n;n/=2){if(tid<n)reductions[tid]=fmaxf(reductions[tid],reductions[tid+n]);__syncthreads();}
    if(tid==0){float next=fmaxf(maximum,reductions[0]);if(next==-INFINITY)next=0.f;alpha=expf(maximum-next);maximum=next;}
    __syncthreads();
    if(tid<TILE){probabilities[tid]=expf(scores[tid]-maximum);reductions[tid]=probabilities[tid];}
    __syncthreads();
    for(int n=TILE/2;n;n/=2){if(tid<n)reductions[tid]=__fadd_rn(reductions[tid],reductions[tid+n]);__syncthreads();}
    if(tid==0)denominator=__fmaf_rn(denominator,alpha,reductions[0]);
    for(int j=0;j<D/128;++j)accumulator[j]*=alpha;
    __syncthreads();
    for(int s=0;s<TILE;++s){
      int64_t t=tile+s;
      if(t>=first&&t<=p){
        float represented_probability=float(type::bfloat16_t(probabilities[s]));
        for(int j=0;j<D/128;++j){int d=tid+j*128;accumulator[j]=__fmaf_rn(represented_probability,float(v[((t%SLOTS)*NK+kv)*D+d]),accumulator[j]);}
      }
    }
    __syncthreads();
  }
  if(!(denominator>0.f)||!isfinite(denominator)){asm volatile("trap;":::"memory");return;}
  for(int j=0;j<D/128;++j)out[tid+j*128]=type::bfloat16_t(accumulator[j]/denominator);
  __syncthreads();
}
}
