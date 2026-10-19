// CPU nvcc only after coordinator approval; never launch these entrypoints.
#include "callback.cuh"
extern "C" __global__ void compile_native256_exports1(mirage::runtime::TaskDesc const* d) {
  gemma31b_native256_v25::selected_down_projection<1>(d);
}
extern "C" __global__ void compile_native256_exports2(mirage::runtime::TaskDesc const* d) {
  gemma31b_native256_v25::selected_down_projection<2>(d);
}
extern "C" __global__ void compile_native256_exports3(mirage::runtime::TaskDesc const* d) {
  gemma31b_native256_v25::selected_down_projection<3>(d);
}
