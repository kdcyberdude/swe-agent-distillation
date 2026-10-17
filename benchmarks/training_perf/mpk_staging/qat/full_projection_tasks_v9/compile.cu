// CPU compiler harness only, never launched.
#include "ordered_reduce.cuh"
extern "C" __global__ void compile_native_N128_three_slices(const float* x,float* y) {
  gemma31b_native_reduce_v9::ordered_fp32_fragments<128,3>(x,y);
}
extern "C" __global__ void compile_native_N64_two_slices(const float* x,float* y) {
  gemma31b_native_reduce_v9::ordered_fp32_fragments<64,2>(x,y);
}
extern "C" __global__ void compile_native_N64_copy_first_slice(const float* x,float* y) {
  gemma31b_native_reduce_v9::ordered_fp32_fragments<64,1>(x,y);
}
