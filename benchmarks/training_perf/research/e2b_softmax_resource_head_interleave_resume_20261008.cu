// Experimental fused BF16-gradient / FP32-probability softmax VJP.
// Reduction order follows the installed PyTorch SoftMax.cu at commit
// cf30153c4c131c8164ee7798e5022d810682e2cb; see research/SoftMax.cu.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/block_reduce.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cfloat>

struct Add {
  __device__ __forceinline__ float combine(float a, float b) const { return a + b; }
  __device__ __forceinline__ float warp_shfl_down(float v, int offset) const {
    return __shfl_down_sync(0xffffffff, v, offset);
  }
};

struct Max {
  __device__ __forceinline__ float combine(float a, float b) const { return a < b ? b : a; }
  __device__ __forceinline__ float warp_shfl_down(float v, int offset) const {
    return __shfl_down_sync(0xffffffff, v, offset);
  }
};

__global__ void fused_forward(const __nv_bfloat16* scores, const __nv_bfloat16* mask,
                              float* probability, __nv_bfloat16* probability16,
                              int h, int m, int n, int64_t mb, int64_t mh,
                              int64_t mm, int64_t mn) {
  extern __shared__ float reduction[];
  const int64_t row = (static_cast<int64_t>(blockIdx.x) / (h * m)) * (h * m) + (blockIdx.x % h) * m + ((blockIdx.x / h) % m), base = row * n;
  const int64_t mask_base = (row / (h * m)) * mb + ((row / m) % h) * mh + (row % m) * mm;
  float values[8], maximum = -FLT_MAX;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = threadIdx.x + j * blockDim.x;
    if (col < n) {
      const float score = __bfloat162float(scores[base + col]);
      values[j] = mask ? __bfloat162float(__float2bfloat16_rn(score + __bfloat162float(mask[mask_base + col * mn]))) : score;
      maximum = maximum < values[j] ? values[j] : maximum;
    }
  }
  float value = at::native::cuda_utils::BlockReduce<float, Max>(maximum, Max(), -FLT_MAX, reduction);
  if (threadIdx.x == 0) reduction[0] = value;
  __syncthreads();
  maximum = reduction[0];
  float sum = 0.f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (threadIdx.x + j * blockDim.x < n) sum += expf(values[j] - maximum);
  }
  value = at::native::cuda_utils::BlockReduce<float, Add>(sum, Add(), 0.f, reduction);
  if (threadIdx.x == 0) reduction[0] = value;
  __syncthreads();
  sum = reduction[0];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = threadIdx.x + j * blockDim.x;
    if (col < n) {
      const float p = expf(values[j] - maximum) / sum;
      if (probability) probability[base + col] = p;
      probability16[base + col] = __float2bfloat16_rn(p);
    }
  }
}

std::vector<torch::Tensor> forward_impl(torch::Tensor scores, c10::optional<torch::Tensor> mask, bool save_probability) {
  TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == at::kBFloat16 && scores.is_contiguous() && scores.dim() == 4);
  const int h = scores.size(1), m = scores.size(2), n = scores.size(3);
  TORCH_CHECK(n > 7168 && n <= 8192, "Initial exact forward targets the eight-register 7-8k reference rows");
  const c10::cuda::CUDAGuard guard(scores.device());
  auto probability = save_probability ? torch::empty_like(scores, scores.options().dtype(at::kFloat)) : torch::Tensor();
  auto probability16 = torch::empty_like(scores);
  const __nv_bfloat16* mask_data = nullptr;
  int64_t mb = 0, mh = 0, mm = 0, mn = 0;
  if (mask.has_value()) {
    TORCH_CHECK(mask->is_cuda() && mask->device() == scores.device() && mask->scalar_type() == at::kBFloat16);
    auto expanded = mask->expand_as(scores);
    mask_data = reinterpret_cast<const __nv_bfloat16*>(expanded.data_ptr<at::BFloat16>());
    mb = expanded.stride(0); mh = expanded.stride(1); mm = expanded.stride(2); mn = expanded.stride(3);
  }
  fused_forward<<<scores.numel() / n, 1024, 32 * sizeof(float), at::cuda::getCurrentCUDAStream()>>>(
    reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr<at::BFloat16>()), mask_data,
    save_probability ? probability.data_ptr<float>() : nullptr, reinterpret_cast<__nv_bfloat16*>(probability16.data_ptr<at::BFloat16>()), h, m, n, mb, mh, mm, mn);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {probability, probability16};
}

std::vector<torch::Tensor> forward(torch::Tensor scores, c10::optional<torch::Tensor> mask) {
  return forward_impl(scores, mask, true);
}

torch::Tensor forward_recompute(torch::Tensor scores, c10::optional<torch::Tensor> mask) {
  return forward_impl(scores, mask, false)[1];
}

__device__ __forceinline__ float product(const float* p, const __nv_bfloat16* g, int i) {
  return __fmul_rn(p[i], __bfloat162float(g[i]));
}

template<bool Cached>
__global__ void fused_vjp(const float* probability, const __nv_bfloat16* gradient,
                         __nv_bfloat16* result, int n) {
  extern __shared__ float cache[];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * n;
  const float* p = probability + base;
  const __nv_bfloat16* g = gradient + base;
  float total = 0.f;
  if constexpr (Cached) {
    // Match the four contiguous products per thread in BackwardSmem.
    for (int vector = threadIdx.x; vector * 4 < n; vector += blockDim.x) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = vector * 4 + j;
        const float v = product(p, g, i);
        cache[i] = v;
        total = total + v;
      }
    }
    float* reduction = cache + n;
    const float reduced = at::native::cuda_utils::BlockReduce<float, Add>(total, Add(), 0.f, reduction);
    if (threadIdx.x == 0) reduction[0] = reduced;
    __syncthreads();
    total = reduction[0];
  } else {
    // Match ilpReduce's FP32 row alignment, vector body and scalar tail.
    const int shift = (base % 4);
    int size = n, origin = 0;
    if (shift) {
      origin = -shift;
      size += shift;
      if (threadIdx.x >= shift && threadIdx.x < size)
        total += product(p, g, origin + threadIdx.x);
      size -= min(static_cast<int>(blockDim.x), size);
      origin += blockDim.x;
    }
    const int last = size % (4 * blockDim.x);
    for (int vector = threadIdx.x; vector * 4 < size - last; vector += blockDim.x) {
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        total += product(p, g, origin + vector * 4 + j);
    }
    for (int i = size - last + threadIdx.x; i < size; i += blockDim.x)
      total += product(p, g, origin + i);
    // The regular reference uses serial per-warp sums, then a serial block sum.
    __syncthreads();
    cache[threadIdx.x] = total;
    __syncthreads();
    if (threadIdx.x < blockDim.x / 32) {
      float warp = 0.f;
      #pragma unroll
      for (int i = 0; i < 32; ++i) warp += cache[threadIdx.x * 32 + i];
      __syncwarp((1u << (blockDim.x / 32)) - 1);
      cache[threadIdx.x] = warp;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float sum = 0.f;
      for (int i = 0; i < blockDim.x / 32; ++i) sum += cache[i];
      cache[0] = sum;
    }
    __syncthreads();
    total = cache[0];
  }
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = Cached ? cache[i] : product(p, g, i);
    result[base + i] = __float2bfloat16_rn(__fmaf_rn(-p[i], total, v));
  }
}

torch::Tensor backward(torch::Tensor probability, torch::Tensor gradient) {
  TORCH_CHECK(probability.is_cuda() && gradient.is_cuda() && probability.device() == gradient.device());
  TORCH_CHECK(probability.scalar_type() == at::kFloat && gradient.scalar_type() == at::kBFloat16);
  TORCH_CHECK(probability.sizes() == gradient.sizes() && probability.is_contiguous() && gradient.is_contiguous());
  const int n = probability.size(-1);
  TORCH_CHECK(n > 1024 && n <= 8192, "This candidate targets reference rows of 1025..8192 keys");
  const c10::cuda::CUDAGuard guard(probability.device());
  auto result = torch::empty_like(gradient);
  int threads = 32;
  const int limit = std::min(n / 4, 1024) / 2;
  while (threads < limit) threads *= 2;
  const dim3 grid(probability.numel() / n);
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* p = probability.data_ptr<float>();
  const auto* g = reinterpret_cast<const __nv_bfloat16*>(gradient.data_ptr<at::BFloat16>());
  auto* out = reinterpret_cast<__nv_bfloat16*>(result.data_ptr<at::BFloat16>());
  if (n % 4 == 0) {
    fused_vjp<true><<<grid, threads, (n + threads / 32) * sizeof(float), stream>>>(p, g, out, n);
  } else {
    fused_vjp<false><<<grid, threads, threads * sizeof(float), stream>>>(p, g, out, n);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return result;
}

// Recompute FP32 probabilities inside the VJP instead of storing the full tensor.
// The forward uses 1024 threads; the original VJP uses 512. Products in shared
// memory let us preserve the latter's arithmetic order without a global buffer.
__global__ void recompute_vjp(const __nv_bfloat16* scores, const __nv_bfloat16* mask,
                              const __nv_bfloat16* gradient, __nv_bfloat16* result,
                              int h, int m, int n, int64_t mb, int64_t mh,
                              int64_t mm, int64_t mn) {
  extern __shared__ float cache[];
  float* reduction = cache + n;
  const int tid = threadIdx.x;
  const int64_t row = (static_cast<int64_t>(blockIdx.x) / (h * m)) * (h * m) + (blockIdx.x % h) * m + ((blockIdx.x / h) % m), base = row * n;
  const int64_t mask_base = (row / (h * m)) * mb + ((row / m) % h) * mh + (row % m) * mm;
  float values[8], probabilities[8], maximum = -FLT_MAX;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = tid + j * 1024;
    if (col < n) {
      const float score = __bfloat162float(scores[base + col]);
      values[j] = mask ? __bfloat162float(__float2bfloat16_rn(score + __bfloat162float(mask[mask_base + col * mn]))) : score;
      maximum = maximum < values[j] ? values[j] : maximum;
    }
  }
  float reduced = at::native::cuda_utils::BlockReduce<float, Max>(maximum, Max(), -FLT_MAX, reduction);
  if (tid == 0) reduction[0] = reduced;
  __syncthreads();
  maximum = reduction[0];
  float total = 0.f;
  #pragma unroll
  for (int j = 0; j < 8; ++j)
    if (tid + j * 1024 < n) total += expf(values[j] - maximum);
  reduced = at::native::cuda_utils::BlockReduce<float, Add>(total, Add(), 0.f, reduction);
  if (tid == 0) reduction[0] = reduced;
  __syncthreads();
  total = reduction[0];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = tid + j * 1024;
    if (col < n) {
      const float p = expf(values[j] - maximum) / total;
      probabilities[j] = p;
      cache[col] = __fmul_rn(p, __bfloat162float(gradient[base + col]));
    }
  }
  __syncthreads();
  total = 0.f;
  if (n % 4 == 0) {
    if (tid < 512) {
      for (int vector = tid; vector * 4 < n; vector += 512) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) total += cache[vector * 4 + j];
      }
    }
    // Sixteen extra all-zero warps leave the reference's final 32-lane tree intact.
    reduced = at::native::cuda_utils::BlockReduce<float, Add>(total, Add(), 0.f, reduction);
    if (tid == 0) reduction[0] = reduced;
  } else {
    if (tid < 512) {
      const int shift = base % 4;
      int size = n, origin = 0;
      if (shift) {
        origin = -shift;
        size += shift;
        if (tid >= shift && tid < size) total += cache[origin + tid];
        size -= min(512, size);
        origin += 512;
      }
      const int last = size % 2048;
      for (int vector = tid; vector * 4 < size - last; vector += 512) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) total += cache[origin + vector * 4 + j];
      }
      for (int i = size - last + tid; i < size; i += 512) total += cache[origin + i];
      reduction[tid] = total;
    }
    __syncthreads();
    if (tid < 16) {
      float warp = 0.f;
      #pragma unroll
      for (int j = 0; j < 32; ++j) warp += reduction[tid * 32 + j];
      __syncwarp(0xffff);
      reduction[tid] = warp;
    }
    __syncthreads();
    if (tid == 0) {
      float sum = 0.f;
      for (int j = 0; j < 16; ++j) sum += reduction[j];
      reduction[0] = sum;
    }
  }
  __syncthreads();
  total = reduction[0];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = tid + j * 1024;
    if (col < n)
      result[base + col] = __float2bfloat16_rn(__fmaf_rn(-probabilities[j], total, cache[col]));
  }
}

torch::Tensor backward_recompute(torch::Tensor scores, c10::optional<torch::Tensor> mask, torch::Tensor gradient) {
  TORCH_CHECK(scores.is_cuda() && gradient.is_cuda() && scores.device() == gradient.device());
  TORCH_CHECK(scores.scalar_type() == at::kBFloat16 && gradient.scalar_type() == at::kBFloat16);
  TORCH_CHECK(scores.dim() == 4 && scores.sizes() == gradient.sizes() && scores.is_contiguous() && gradient.is_contiguous());
  const int h = scores.size(1), m = scores.size(2), n = scores.size(3);
  TORCH_CHECK(n > 7168 && n <= 8192, "Recomputed VJP targets the qualified 7-8k rows");
  const c10::cuda::CUDAGuard guard(scores.device());
  auto result = torch::empty_like(scores);
  const __nv_bfloat16* mask_data = nullptr;
  int64_t mb = 0, mh = 0, mm = 0, mn = 0;
  if (mask.has_value()) {
    TORCH_CHECK(mask->is_cuda() && mask->device() == scores.device() && mask->scalar_type() == at::kBFloat16);
    auto expanded = mask->expand_as(scores);
    mask_data = reinterpret_cast<const __nv_bfloat16*>(expanded.data_ptr<at::BFloat16>());
    mb = expanded.stride(0); mh = expanded.stride(1); mm = expanded.stride(2); mn = expanded.stride(3);
  }
  recompute_vjp<<<scores.numel() / n, 1024, (n + 512) * sizeof(float), at::cuda::getCurrentCUDAStream()>>>(
    reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr<at::BFloat16>()), mask_data,
    reinterpret_cast<const __nv_bfloat16*>(gradient.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(result.data_ptr<at::BFloat16>()), h, m, n, mb, mh, mm, mn);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("backward", &backward); m.def("forward", &forward);
  m.def("forward_recompute", &forward_recompute); m.def("backward_recompute", &backward_recompute);
}
