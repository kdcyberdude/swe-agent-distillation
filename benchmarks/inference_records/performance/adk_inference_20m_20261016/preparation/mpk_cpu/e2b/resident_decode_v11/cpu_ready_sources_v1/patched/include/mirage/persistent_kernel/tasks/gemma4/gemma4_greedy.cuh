// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tasks/common/common_header.cuh"
namespace kernel {
__device__ __forceinline__ bool gemma4_better(float value,long long index,float best,long long best_index) {
  return value>best || (value==best && index<best_index);
}
__device__ __forceinline__ void gemma4_reduce_max(float &value,long long &index) {
  static_assert(NUM_THREADS==128);
  __shared__ float warp_values[4];
  __shared__ long long warp_indices[4];
  for(int delta=16;delta;delta>>=1) {
    float v=__shfl_down_sync(0xffffffffu,value,delta);
    long long i=__shfl_down_sync(0xffffffffu,index,delta);
    if(gemma4_better(v,i,value,index)){value=v;index=i;}
  }
  if((threadIdx.x&31)==0){warp_values[threadIdx.x>>5]=value;warp_indices[threadIdx.x>>5]=index;}
  __syncthreads();
  if(threadIdx.x==0) {
    for(int i=1;i<4;i++) if(gemma4_better(warp_values[i],warp_indices[i],value,index)) {
      value=warp_values[i];index=warp_indices[i];
    }
  }
}
// One128-thread persistent task per1024-vocabulary tile. No standalone launch.
template<typename T> __device__ __forceinline__ void gemma4_greedy_partial(
    void const *input,void *max_output,void *index_output,int tile) {
  if(blockDim.x!=128 || tile<0 || tile>=256){asm volatile("trap;");return;}
  T const *logits=static_cast<T const*>(input);
  float best=-INFINITY;long long index=0x7fffffffffffffffLL;
  for(int i=threadIdx.x;i<1024;i+=128) {
    float value=float(logits[i]);
    if(!isfinite(value)){asm volatile("trap;");return;}
    long long candidate=static_cast<long long>(tile)*1024+i;
    if(gemma4_better(value,candidate,best,index)){best=value;index=candidate;}
  }
  gemma4_reduce_max(best,index);
  if(threadIdx.x==0) {
    *static_cast<float*>(max_output)=best;
    *static_cast<long long*>(index_output)=index;
    __threadfence();
  }
  __syncthreads();
}
// Separate next-token output: never write current token/position inside the DAG.
__device__ __forceinline__ void gemma4_greedy_final(
    void const *max_input,void const *index_input,void *next_token) {
  if(blockDim.x!=128){asm volatile("trap;");return;}
  float const *values=static_cast<float const*>(max_input);
  long long const *indices=static_cast<long long const*>(index_input);
  float best=-INFINITY;long long index=0x7fffffffffffffffLL;
  for(int i=threadIdx.x;i<256;i+=128) {
    float value=values[i];long long candidate=indices[i];
    if(!isfinite(value) || candidate<0 || candidate>=262144){asm volatile("trap;");return;}
    if(gemma4_better(value,candidate,best,index)){best=value;index=candidate;}
  }
  gemma4_reduce_max(best,index);
  if(threadIdx.x==0){*static_cast<long long*>(next_token)=index;__threadfence();}
  __syncthreads();
}
} // namespace kernel
