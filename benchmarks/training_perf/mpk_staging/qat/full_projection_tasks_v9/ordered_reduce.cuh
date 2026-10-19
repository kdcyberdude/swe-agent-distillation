// Original nativeMarlin BF16 Mblock8 FP32 C_tmp layout and ordered additions.
#pragma once
#include <cuda_runtime.h>
namespace gemma31b_native_reduce_v9 {
template<int TileN,int Slices>
__device__ __forceinline__ void ordered_fp32_fragments(
    float const* __restrict__ partials,float* __restrict__ output) {
  static_assert(TileN==64 || TileN==128,"Original native B1 tileN");
  static_assert(Slices>=1 && Slices<=512,"Explicit bounded native slice count");
  constexpr int active_threads=TileN/2;
  constexpr int capacity=16*TileN;
  if(blockDim.x!=128 || blockDim.y!=1 || blockDim.z!=1) {
    asm volatile("trap;" ::: "memory");return;
  }
  for(int index=threadIdx.x;index<capacity;index+=128) {
    // Native global_reduce_fp32 iterates int4groups k=0,2,4,6 for Mblock8.
    int const group=(index/4)/active_threads;
    if(group&1)continue; // Native padding holes are never read or overwritten.
    float value=partials[index]; // Copy, never add0 (preserve signedzero).
    #pragma unroll 1
    for(int slice=1;slice<Slices;++slice)
      value=__fadd_rn(partials[slice*capacity+index],value);
    output[index]=value;
  }
}
} // namespace gemma31b_native_reduce_v9
