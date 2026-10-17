// CPU nvcc instantiation only. No host entry point, allocation, query or launch.
#include "runtime_header.h"
using mirage::runtime::RuntimeConfig;
using mirage::runtime::TaskDesc;
#include "gemma4_greedy.cuh"
#include "resident_control.cuh"
extern "C" __global__ void compile_gemma4_partial(TaskDesc *task) {
  kernel::gemma4_greedy_partial<type::bfloat16_t>(task->input_ptrs[0],task->output_ptrs[0],task->output_ptrs[1],task->task_metadata.task_offset);
}
extern "C" __global__ void compile_gemma4_final(TaskDesc *task) {
  kernel::gemma4_greedy_final(task->input_ptrs[0],task->input_ptrs[1],task->output_ptrs[0]);
}
extern "C" __global__ void compile_resident_end(RuntimeConfig config) {
  if(threadIdx.x==0)gemma4_resident_end(config,1);
}
