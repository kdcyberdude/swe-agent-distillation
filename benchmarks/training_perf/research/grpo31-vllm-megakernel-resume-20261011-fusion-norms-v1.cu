// Default-off H5376/BF16 two-norm + residual operation. Native-op agreement unqualified.
// Reduction structure follows local vLLM layernorm_kernels.cu; installed DSO provenance differs.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cub/cub.cuh>
#if CUB_VERSION >= 200800
#include <cuda/std/functional>
using AddOp = cuda::std::plus<>;
#else
using AddOp = cub::Sum;
#endif

constexpr int H = 5376;
constexpr int V = 8;
constexpr int THREADS = H / V;
struct alignas(16) Vec { __nv_bfloat16 x[V]; };

__global__ void fused_norm_residual_norm(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    __nv_bfloat16* __restrict__ normalized,
    __nv_bfloat16* __restrict__ residual_out,
    float eps1, float eps2) {
  using Reduce = cub::BlockReduce<float, 1024>;
  __shared__ typename Reduce::TempStorage storage;
  __shared__ float inv_rms;
  const int rowvec = blockIdx.x * THREADS + threadIdx.x;
  const Vec a = reinterpret_cast<const Vec*>(input)[rowvec];
  float variance = 0.f;
#pragma unroll
  for (int j = 0; j < V; ++j) {
    float x = __bfloat162float(a.x[j]);
    variance += x * x;
  }
  variance = Reduce(storage).Reduce(variance, AddOp{}, blockDim.x);
  if (threadIdx.x == 0) inv_rms = rsqrtf(variance / H + eps1);
  __syncthreads();
  const Vec r = reinterpret_cast<const Vec*>(residual)[rowvec];
  const Vec weight1 = reinterpret_cast<const Vec*>(w1)[threadIdx.x];
  Vec sum;
#pragma unroll
  for (int j = 0; j < V; ++j) {
    float x = __bfloat162float(a.x[j]);
    float w = __bfloat162float(weight1.x[j]);
    // Mandatory native first-normalization BF16 store/load boundary.
    __nv_bfloat16 first = __float2bfloat16_rn(x * inv_rms * w);
    // Mandatory BF16 aten.add result before second variance and residual return.
    sum.x[j] = __float2bfloat16_rn(__bfloat162float(first) + __bfloat162float(r.x[j]));
  }
  reinterpret_cast<Vec*>(residual_out)[rowvec] = sum;
  variance = 0.f;
#pragma unroll
  for (int j = 0; j < V; ++j) {
    float x = __bfloat162float(sum.x[j]);
    variance += x * x;
  }
  __syncthreads();  // Reuse the same CUB storage only after first reduction consumers finish.
  variance = Reduce(storage).Reduce(variance, AddOp{}, blockDim.x);
  if (threadIdx.x == 0) inv_rms = rsqrtf(variance / H + eps2);
  __syncthreads();
  const Vec weight2 = reinterpret_cast<const Vec*>(w2)[threadIdx.x];
  Vec output;
#pragma unroll
  for (int j = 0; j < V; ++j) {
    float x = __bfloat162float(sum.x[j]);
    float w = __bfloat162float(weight2.x[j]);
    output.x[j] = __float2bfloat16_rn(x * inv_rms * w);
  }
  reinterpret_cast<Vec*>(normalized)[rowvec] = output;
}

extern "C" int launch_norms(
    const void* input, const void* residual, const void* w1, const void* w2,
    void* normalized, void* residual_out, int rows, float eps1, float eps2, void* stream) {
  if (rows != 1 && rows != 2) return int(cudaErrorInvalidValue);
  fused_norm_residual_norm<<<rows, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(input), static_cast<const __nv_bfloat16*>(residual),
      static_cast<const __nv_bfloat16*>(w1), static_cast<const __nv_bfloat16*>(w2),
      static_cast<__nv_bfloat16*>(normalized), static_cast<__nv_bfloat16*>(residual_out), eps1, eps2);
  return int(cudaGetLastError());
}
