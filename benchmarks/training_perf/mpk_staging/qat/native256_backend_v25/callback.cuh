// Original-QAT native256 task callback preparation. Requires two-pool runtime.
#pragma once
#include "original_CTA_rows_128_256.cuh"
#include "runtime_header.h"
namespace gemma31b_native256_v25 {
template<int ExpectedExports>
__device__ __forceinline__ void selected_down_projection(
    mirage::runtime::TaskDesc const* task_desc) {
  static_assert(ExpectedExports>=1 && ExpectedExports<=3,"TaskDesc output bound");
  // Uniform fail-closed guard before entering original full-CTA barriers.
  if(blockDim.x!=256 || blockDim.y!=1 || blockDim.z!=1 ||
     task_desc->task_metadata.task_offset<0 ||
     task_desc->task_metadata.task_offset>=128) {
    asm volatile("trap;" ::: "memory");return;
  }
  int4* rows[ExpectedExports];
  #pragma unroll
  for(int i=0;i<ExpectedExports;++i)
    rows[i]=static_cast<int4*>(task_desc->output_ptrs[i]);
  constexpr auto bf16=vllm::kBFloat16.id(),u4b8=vllm::kU4B8.id();
  // Exact selected original N5376/K21504/sms128/N128/K128/threads256.
  // Original A, repacked B, and permuted BF16 scale pointers are unchanged.
  marlin::original_CTA_rows_v11<bf16,u4b8,bf16,bf16,
      256,1,8,8,true,4,2,false>(
      static_cast<int4 const*>(task_desc->input_ptrs[0]),
      static_cast<int4 const*>(task_desc->input_ptrs[1]),
      static_cast<int4*>(task_desc->input_ptrs[3]),
      nullptr,nullptr,nullptr,
      static_cast<int4 const*>(task_desc->input_ptrs[2]),
      nullptr,nullptr,1,5376,21504,21504,nullptr,false,false,true,
      101376,task_desc->task_metadata.task_offset,128,rows,ExpectedExports);
}
} // namespace gemma31b_native256_v25
