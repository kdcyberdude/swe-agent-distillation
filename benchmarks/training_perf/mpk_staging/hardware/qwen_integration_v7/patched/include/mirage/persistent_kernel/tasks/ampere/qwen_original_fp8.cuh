// Original Qwen E4M3/block128 represented operands. CPU-prepared Task128 body.
#pragma once
#include <cstdint>
#include <cuda_bf16.h>

namespace qwen_original_fp8_v5 {
__device__ __forceinline__ void mma_e4m3_k32(
    const uint32_t a[4], const uint32_t b[2], float c[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(c[0]),"=f"(c[1]),"=f"(c[2]),"=f"(c[3])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),
        "f"(c[0]),"f"(c[1]),"f"(c[2]),"f"(c[3]));
}

// One64-column output tile. K may span the entire original projection; input
// scales[M,K/128] and weight scales[1,K/128] are original FP32 values. A tile
// must lie wholly inside one original128-column weight-quantization group.
// There is no quantization, dequantized-weight allocation, or TF32 arithmetic.
template<int M,int K>
__device__ __forceinline__ void projection_n64(
    const uint8_t* activation, const uint8_t* weight,
    const float* activation_scale, const float* weight_scale,
    __nv_bfloat16* output) {
  static_assert(M>0 && M<=16 && K>0 && K%128==0,"Original block128 projection");
  const int warp=threadIdx.x/32,lane=threadIdx.x%32;
  if(warp>=4)return;
  const int group=lane/4,pair=lane%4;
  constexpr int KG=K/128;
  #pragma unroll
  for(int subtile=0;subtile<2;++subtile){
    float accumulated[4]={0.f,0.f,0.f,0.f};
    #pragma unroll 1
    for(int block=0;block<KG;++block){
      float dot[4]={0.f,0.f,0.f,0.f};
      #pragma unroll
      for(int chunk=0;chunk<4;++chunk){
        const int k=block*128+chunk*32+pair*4;
        uint32_t a[4],b[2];
        a[0]=group<M ? *reinterpret_cast<const uint32_t*>(activation+group*K+k) : 0;
        a[1]=group+8<M ? *reinterpret_cast<const uint32_t*>(activation+(group+8)*K+k) : 0;
        a[2]=group<M ? *reinterpret_cast<const uint32_t*>(activation+group*K+k+16) : 0;
        a[3]=group+8<M ? *reinterpret_cast<const uint32_t*>(activation+(group+8)*K+k+16) : 0;
        const int n=warp*16+subtile*8+group;
        b[0]=*reinterpret_cast<const uint32_t*>(weight+n*K+k);
        b[1]=*reinterpret_cast<const uint32_t*>(weight+n*K+k+16);
        mma_e4m3_k32(a,b,dot);
      }
      // Actual retained native Triton PTX: mul(dot,As), then fma(*Bs,acc).
      // Do not replace this with separately rounded second multiply and add.
      const float sa0=group<M ? activation_scale[group*KG+block] : 0.f;
      const float sa1=group+8<M ? activation_scale[(group+8)*KG+block] : 0.f;
      const float sw=weight_scale[block];
      accumulated[0]=__fmaf_rn(__fmul_rn(dot[0],sa0),sw,accumulated[0]);
      accumulated[1]=__fmaf_rn(__fmul_rn(dot[1],sa0),sw,accumulated[1]);
      accumulated[2]=__fmaf_rn(__fmul_rn(dot[2],sa1),sw,accumulated[2]);
      accumulated[3]=__fmaf_rn(__fmul_rn(dot[3],sa1),sw,accumulated[3]);
    }
    const int n=warp*16+subtile*8+pair*2;
    if(group<M){output[group*64+n]=__float2bfloat16_rn(accumulated[0]);output[group*64+n+1]=__float2bfloat16_rn(accumulated[1]);}
    if(group+8<M){output[(group+8)*64+n]=__float2bfloat16_rn(accumulated[2]);output[(group+8)*64+n+1]=__float2bfloat16_rn(accumulated[3]);}
  }
}
}  // namespace qwen_original_fp8_v5
