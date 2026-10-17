// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace kernel {
// Pinned compiled native GELU keeps FP32 through the up multiplication.
// The caller casts only the final product to BF16. Use without fast-math:
// native Triton uses libdevice tanh, rather than tanh.approx.f32.
__device__ __forceinline__ float gemma4_compiled_gelu(float x) {
  float cube = __fmul_rn(__fmul_rn(x, x), x);
  float inner = __fmul_rn(0.7978845608028654f,
                          __fmaf_rn(cube, 0.044715f, x));
  return __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.0f, tanhf(inner)));
}
} // namespace kernel
