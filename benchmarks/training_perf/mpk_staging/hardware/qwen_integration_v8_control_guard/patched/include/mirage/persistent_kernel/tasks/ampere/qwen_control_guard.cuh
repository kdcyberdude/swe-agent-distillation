#pragma once
#include <cuda_runtime.h>
namespace qwen_gdn_control_v8 {
// This representative task accepts actual five-token requests only. Native
// null-request fallback is deliberately not a registered Task129 input mode.
__device__ __forceinline__ bool controls_valid(int const *c,int slots) {
  return slots>=2 && slots<=6 && c[0]==0 && c[1]==5 && c[2]>=1 && c[2]<=5
      && c[3]>=1 && c[3]<slots && c[4]>=1 && c[4]<slots
      && c[5]>=1 && c[5]<slots && c[6]>=1 && c[6]<slots
      && c[7]>=1 && c[7]<slots;
}
// Snapshot immutable external control before scratch is reused by arithmetic.
// All threads observe the same decision, including under NDEBUG. Duplicate
// positive slot IDs remain valid. No state/output writes occur in this guard.
template<int StateSlots>
__device__ __forceinline__ void guard(int const *control,
                                     unsigned char *scratch,int (&validated)[8]) {
  static_assert(StateSlots>=2 && StateSlots<=6,"Original compact state capacity");
  if(blockDim.x!=128 || blockDim.y!=1 || blockDim.z!=1) {
    asm volatile("trap;" ::: "memory");
    return;
  }
  int *shared_control=reinterpret_cast<int *>(scratch);
  if(threadIdx.x==0) {
    #pragma unroll
    for(int i=0;i<8;++i)shared_control[i]=control[i];
    shared_control[8]=controls_valid(shared_control,StateSlots) ? 1 : 0;
  }
  __syncthreads();
  if(shared_control[8]==0) {
    asm volatile("trap;" ::: "memory");
    return;
  }
  #pragma unroll
  for(int i=0;i<8;++i)validated[i]=shared_control[i];
  // Every thread must finish taking its private snapshot before the existing
  // GDN callback repurposes this same dynamic allocation for recurrent math.
  __syncthreads();
}
} // namespace qwen_gdn_control_v8
