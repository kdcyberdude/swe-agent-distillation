// Compile real pinned MPK task for an E2B hidden1536 decode projection tile.
// No host entry point, CUDA runtime/device queries, allocation or launch.
#include "tasks/ampere/linear.cuh"
extern "C" __global__ void e2b_linear_tile(void const* x, void const* w, void* out) {
  kernel::linear_kernel<type::bfloat16_t,1,64,1536,1536>(x,w,nullptr,out,1,false);
}
