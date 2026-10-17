// Compile-only callback instantiations; no host launch/device probe.
#include "gemma4_elementwise.cuh"
#include "runtime_header.h"
using T=type::bfloat16_t;
using mirage::runtime::TaskDesc;
extern "C" __global__ void ew1536(TaskDesc *t) {
  kernel::gemma4_elementwise_task_impl<T,0,1536>(t->input_ptrs[0],t->input_ptrs[1],t->output_ptrs[0]);
  kernel::gemma4_elementwise_task_impl<T,1,1536>(t->input_ptrs[0],t->input_ptrs[1],t->output_ptrs[0]);
  kernel::gemma4_elementwise_task_impl<T,9,1536,0>(t->input_ptrs[0],t->input_ptrs[1],t->output_ptrs[0]);
  kernel::gemma4_elementwise_task_impl<T,9,1536,1>(t->input_ptrs[0],t->input_ptrs[1],t->output_ptrs[0]);
}
extern "C" __global__ void gelu6144(TaskDesc *t) {
  kernel::gemma4_elementwise_task_impl<T,6,6144>(t->input_ptrs[0],nullptr,t->output_ptrs[0]);
}
extern "C" __global__ void gelu12288(TaskDesc *t) {
  kernel::gemma4_elementwise_task_impl<T,6,12288>(t->input_ptrs[0],nullptr,t->output_ptrs[0]);
}
extern "C" __global__ void ple256(TaskDesc *t) {
  kernel::gemma4_elementwise_task_impl<T,5,256>(t->input_ptrs[0],nullptr,t->output_ptrs[0]);
  kernel::gemma4_elementwise_task_impl<T,8,256,8704>(t->input_ptrs[0],nullptr,t->output_ptrs[0]);
}
extern "C" __global__ void lookup(TaskDesc *t) {
  kernel::gemma4_elementwise_task_impl<T,7,1536,-262144>(t->input_ptrs[0],t->input_ptrs[1],t->output_ptrs[0]);
  kernel::gemma4_elementwise_task_impl<T,7,8960,262144>(t->input_ptrs[0],t->input_ptrs[1],t->output_ptrs[0]);
}
extern "C" __global__ void softcap(TaskDesc *t) {
  kernel::gemma4_elementwise_task_impl<T,2,262144>(t->input_ptrs[0],nullptr,t->output_ptrs[0]);
  kernel::gemma4_elementwise_task_impl<T,3,262144>(t->input_ptrs[0],nullptr,t->output_ptrs[0]);
  kernel::gemma4_elementwise_task_impl<T,4,262144>(t->input_ptrs[0],nullptr,t->output_ptrs[0]);
}
