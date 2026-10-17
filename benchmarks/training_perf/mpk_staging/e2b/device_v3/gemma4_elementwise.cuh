// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tasks/common/common_header.cuh"
namespace kernel {
// MODE0 add,1mul,2divide30,3tanh,4multiply30,5GELUtanh,6GELUtanh*up,
// MODE7 embeddinglookup (A=int64token[1],B=BF16[V,N]),8slice(A[width],offsetAUX).
// Every callback is one B1 decode task; native learned scalar multiply usesMODE9.
// Native CUDA activation/RoPE comparison remains a required GPU admission gate.
template<typename T> __device__ __forceinline__ T gemma4_gelu_tanh(T input) {
  float x=static_cast<float>(input);
  // Original GELU(tanh) polynomial; materialize BF16 before gated multiply.
  float cube=__fmul_rn(__fmul_rn(x,x),x);
  float inner=__fmul_rn(0.7978845608028654f,__fadd_rn(x,__fmul_rn(0.044715f,cube)));
  return T(__fmul_rn(__fmul_rn(0.5f,x),__fadd_rn(1.0f,tanhf(inner))));
}
template<typename T,int MODE,int N,int AUX=0>
__device__ __forceinline__ void gemma4_elementwise_task_impl(
    void const *a_ptr,void const *b_ptr,void *out_ptr) {
  static_assert(NUM_THREADS==128);
  static_assert(MODE>=0 && MODE<=9 && N>0);
  T const *a=static_cast<T const *>(a_ptr);
  T const *b=static_cast<T const *>(b_ptr);
  T *out=static_cast<T *>(out_ptr);
  if constexpr(MODE==7) {
    int64_t token=*static_cast<int64_t const *>(a_ptr);
    // PLE's out-of-range-token behavior maps to row0; ordinary embedding must
    // reject invalid input rather than introduce an untrained token mapping.
    if constexpr(AUX>0) { if(token<0 || token>=AUX) token=0; }
    else { assert(token>=0 && token < -AUX); }
    for(int i=threadIdx.x;i<N;i+=128) out[i]=b[token*N+i];
  } else {
    for(int i=threadIdx.x;i<N;i+=128) {
      if constexpr(MODE==0) out[i]=T(__fadd_rn(float(a[i]),float(b[i])));
      if constexpr(MODE==1) out[i]=T(__fmul_rn(float(a[i]),float(b[i])));
      if constexpr(MODE==2) out[i]=T(__fdiv_rn(float(a[i]),30.0f));
      if constexpr(MODE==3) out[i]=T(tanhf(float(a[i])));
      if constexpr(MODE==4) out[i]=T(__fmul_rn(float(a[i]),30.0f));
      if constexpr(MODE==5) out[i]=gemma4_gelu_tanh(a[i]);
      if constexpr(MODE==6) {
        T gate=gemma4_gelu_tanh(a[i]);
        out[i]=T(__fmul_rn(float(gate),float(a[N+i])));
      }
      if constexpr(MODE==8) out[i]=a[AUX+i];
      if constexpr(MODE==9) {
        float scalar;
        if constexpr(AUX==1) scalar=*static_cast<float const *>(b_ptr);
        else scalar=float(b[0]);
        out[i]=T(__fmul_rn(float(a[i]),scalar));
      }
    }
  }
  __syncthreads();
}
} // namespace kernel
