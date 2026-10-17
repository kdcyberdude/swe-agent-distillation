// CPU nvcc compilation only: no host entry point or launch.
#include "gemma4_primitives.cuh"
#include "runtime_header.h"
using mirage::runtime::TaskDesc;
using BF16=type::bfloat16_t;
extern "C" __global__ void compile_norm256(TaskDesc *t) {
  kernel::gemma4_rmsnorm_task_impl<BF16,256,true>(t->input_ptrs[0],t->input_ptrs[1],t->output_ptrs[0]);
}
extern "C" __global__ void compile_norm512(TaskDesc *t) {
  kernel::gemma4_rmsnorm_task_impl<BF16,512,true>(t->input_ptrs[0],t->input_ptrs[1],t->output_ptrs[0]);
}
extern "C" __global__ void compile_norm1536(TaskDesc *t) {
  kernel::gemma4_rmsnorm_task_impl<BF16,1536,true>(t->input_ptrs[0],t->input_ptrs[1],t->output_ptrs[0]);
}
extern "C" __global__ void compile_vnorm256(TaskDesc *t) {
  kernel::gemma4_rmsnorm_task_impl<BF16,256,false>(t->input_ptrs[0],nullptr,t->output_ptrs[0]);
}
extern "C" __global__ void compile_vnorm512(TaskDesc *t) {
  kernel::gemma4_rmsnorm_task_impl<BF16,512,false>(t->input_ptrs[0],nullptr,t->output_ptrs[0]);
}
extern "C" __global__ void compile_rope256(TaskDesc *t) {
  kernel::gemma4_rope_task_impl<BF16,8,256>(t->input_ptrs[0],t->input_ptrs[1],t->input_ptrs[2],t->output_ptrs[0]);
}
extern "C" __global__ void compile_rope512(TaskDesc *t) {
  kernel::gemma4_rope_task_impl<BF16,8,512>(t->input_ptrs[0],t->input_ptrs[1],t->input_ptrs[2],t->output_ptrs[0]);
}
