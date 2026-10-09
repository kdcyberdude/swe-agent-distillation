// Packed local probabilities with the original dense softmax VJP order.
// Adapted from the verified softmax_backward.cu / installed PyTorch reduction;
// see PYTORCH-LICENSE.txt. Dense-dP mode retains score-gradient zero signs;
// compact-dP mode canonicalizes outside-band zeros and has separate gates.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/block_reduce.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

struct Add {
  __device__ __forceinline__ float combine(float a, float b) const { return a + b; }
  __device__ __forceinline__ float warp_shfl_down(float v, int o) const { return __shfl_down_sync(0xffffffff, v, o); }
};

__device__ __forceinline__ float probability(const float* packed, int column, int origin) {
  const int local = column - origin;
  return local >= 0 && local < 577 ? packed[local] : 0.f;
}

template<bool PackedGradient>
__device__ __forceinline__ float product(const float* packed, const __nv_bfloat16* gradient,
                                        int column, int origin) {
  float g;
  if constexpr (PackedGradient) {
    const int local = column - origin;
    // Experimental finite-input path: outside-band score gradients become
    // positive zero. Full attention/training gradients require separate gates.
    g = local >= 0 && local < 577 ? __bfloat162float(gradient[local]) : 0.f;
  } else {
    // Dense path retains outside-window signs and 0 * nonfinite behavior.
    g = __bfloat162float(gradient[column]);
  }
  return __fmul_rn(probability(packed, column, origin), g);
}

template<bool Cached, bool PackedGradient, bool HaloScore = false>
__global__ void packed_vjp(const float* packed_probability, const __nv_bfloat16* gradient,
                           __nv_bfloat16* result, int tokens, int padded, __nv_bfloat16* halo = nullptr) {
  extern __shared__ float cache[];
  const int64_t row = blockIdx.x, base = row * tokens;
  const int query = row % tokens, origin = (query / 64) * 64 - 512;
  const float* p = packed_probability + (row / tokens * padded + query) * 577;
  const __nv_bfloat16* g = gradient + (PackedGradient ? (row / tokens * padded + query) * 577 : base);
  float total = 0.f;
  if constexpr (Cached) {
    for (int vector = threadIdx.x; vector * 4 < tokens; vector += blockDim.x) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = vector * 4 + j;
        const float v = product<PackedGradient>(p, g, i, origin);
        cache[i] = v;
        total = total + v;
      }
    }
    float* reduction = cache + tokens;
    const float reduced = at::native::cuda_utils::BlockReduce<float, Add>(total, Add(), 0.f, reduction);
    if (threadIdx.x == 0) reduction[0] = reduced;
    __syncthreads(); total = reduction[0];
  } else {
    // Logical dense-row alignment determines the same scalar prefix, vector
    // body, tail and serial warp/block sums as the reference implementation.
    const int shift = base % 4;
    int size = tokens, start = 0;
    if (shift) {
      start = -shift;
      size += shift;
      if (threadIdx.x >= shift && threadIdx.x < size)
        total += product<PackedGradient>(p, g, start + threadIdx.x, origin);
      size -= min(static_cast<int>(blockDim.x), size);
      start += blockDim.x;
    }
    const int last = size % (4 * blockDim.x);
    for (int vector = threadIdx.x; vector * 4 < size - last; vector += blockDim.x) {
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        total += product<PackedGradient>(p, g, start + vector * 4 + j, origin);
    }
    for (int i = size - last + threadIdx.x; i < size; i += blockDim.x)
      total += product<PackedGradient>(p, g, start + i, origin);
    __syncthreads(); cache[threadIdx.x] = total; __syncthreads();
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
    __syncthreads(); total = cache[0];
  }
  for (int i = threadIdx.x; i < tokens; i += blockDim.x) {
    const float v = Cached ? cache[i] : product<PackedGradient>(p, g, i, origin);
    result[base + i] = __float2bfloat16_rn(__fmaf_rn(-probability(p, i, origin), total, v));
  }
  if constexpr (HaloScore) {
    const int width = 640 + tokens % 64, halo_origin = max(0, (query / 64) * 64 - 576);
    const int64_t packed_row = row / tokens * padded + query;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
      const int column = halo_origin + j;
      const float v = column < tokens ? (Cached ? cache[column] : product<PackedGradient>(p, g, column, origin)) : 0.f;
      const float prob = column < tokens ? probability(p, column, origin) : 0.f;
      halo[packed_row * width + j] = __float2bfloat16_rn(__fmaf_rn(-prob, total, v));
    }
  }
}

torch::Tensor backward(torch::Tensor p32, torch::Tensor gradient) {
  TORCH_CHECK(p32.is_cuda() && gradient.is_cuda() && p32.device() == gradient.device());
  TORCH_CHECK(p32.scalar_type() == at::kFloat && gradient.scalar_type() == at::kBFloat16);
  TORCH_CHECK(p32.is_contiguous() && gradient.is_contiguous() && p32.dim() == 5 && gradient.dim() == 4);
  const int tokens = gradient.size(-1), padded = p32.size(2) * 64;
  TORCH_CHECK(tokens > 7168 && tokens <= 8192 && gradient.size(0) == 1 && gradient.size(1) == 8 && gradient.size(2) == tokens);
  TORCH_CHECK(p32.size(0) == 1 && p32.size(1) == 8 && p32.size(3) == 64 && p32.size(4) == 577 && padded == ((tokens + 63) / 64) * 64);
  const c10::cuda::CUDAGuard guard(p32.device());
  auto result = torch::empty_like(gradient);
  const int threads = 512;
  const dim3 grid(8 * tokens);
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* g = reinterpret_cast<const __nv_bfloat16*>(gradient.data_ptr<at::BFloat16>());
  auto* out = reinterpret_cast<__nv_bfloat16*>(result.data_ptr<at::BFloat16>());
  if (tokens % 4 == 0)
    packed_vjp<true, false><<<grid, threads, (tokens + threads / 32) * sizeof(float), stream>>>(p32.data_ptr<float>(), g, out, tokens, padded);
  else
    packed_vjp<false, false><<<grid, threads, threads * sizeof(float), stream>>>(p32.data_ptr<float>(), g, out, tokens, padded);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return result;
}

torch::Tensor backward_packed(torch::Tensor p32, torch::Tensor gradient, int64_t tokens) {
  TORCH_CHECK(p32.is_cuda() && gradient.is_cuda() && p32.device() == gradient.device());
  TORCH_CHECK(p32.scalar_type() == at::kFloat && gradient.scalar_type() == at::kBFloat16);
  TORCH_CHECK(p32.is_contiguous() && gradient.is_contiguous() && p32.dim() == 5 && p32.sizes() == gradient.sizes());
  const int padded = p32.size(2) * 64;
  TORCH_CHECK(tokens > 7168 && tokens <= 8192 && padded == ((tokens + 63) / 64) * 64);
  TORCH_CHECK(p32.size(0) == 1 && p32.size(1) == 8 && p32.size(3) == 64 && p32.size(4) == 577);
  const c10::cuda::CUDAGuard guard(p32.device());
  auto result = torch::empty({1, 8, tokens, tokens}, gradient.options());
  const int threads = 512;
  const dim3 grid(8 * tokens);
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* g = reinterpret_cast<const __nv_bfloat16*>(gradient.data_ptr<at::BFloat16>());
  auto* out = reinterpret_cast<__nv_bfloat16*>(result.data_ptr<at::BFloat16>());
  if (tokens % 4 == 0)
    packed_vjp<true, true><<<grid, threads, (tokens + threads / 32) * sizeof(float), stream>>>(p32.data_ptr<float>(), g, out, tokens, padded);
  else
    packed_vjp<false, true><<<grid, threads, threads * sizeof(float), stream>>>(p32.data_ptr<float>(), g, out, tokens, padded);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return result;
}

std::vector<torch::Tensor> backward_packed_halo(torch::Tensor p32, torch::Tensor gradient, int64_t tokens) {
  TORCH_CHECK(p32.is_cuda() && gradient.is_cuda() && p32.device() == gradient.device());
  TORCH_CHECK(p32.scalar_type() == at::kFloat && gradient.scalar_type() == at::kBFloat16);
  TORCH_CHECK(p32.is_contiguous() && gradient.is_contiguous() && p32.dim() == 5 && p32.sizes() == gradient.sizes());
  const int padded = p32.size(2) * 64, width = 640 + tokens % 64;
  TORCH_CHECK(tokens > 7168 && tokens <= 8192 && padded == ((tokens + 63) / 64) * 64);
  TORCH_CHECK(p32.size(0) == 1 && p32.size(1) == 8 && p32.size(3) == 64 && p32.size(4) == 577);
  const c10::cuda::CUDAGuard guard(p32.device());
  auto result = torch::empty({1, 8, tokens, tokens}, gradient.options());
  // Unlaunched padded query rows stay zero; valid rows overwrite every column.
  auto halo = torch::zeros({1, 8, padded / 64, 64, width}, gradient.options());
  const int threads = 512;
  const dim3 grid(8 * tokens);
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* g = reinterpret_cast<const __nv_bfloat16*>(gradient.data_ptr<at::BFloat16>());
  auto* out = reinterpret_cast<__nv_bfloat16*>(result.data_ptr<at::BFloat16>());
  auto* compact = reinterpret_cast<__nv_bfloat16*>(halo.data_ptr<at::BFloat16>());
  if (tokens % 4 == 0)
    packed_vjp<true, true, true><<<grid, threads, (tokens + threads / 32) * sizeof(float), stream>>>(p32.data_ptr<float>(), g, out, tokens, padded, compact);
  else
    packed_vjp<false, true, true><<<grid, threads, threads * sizeof(float), stream>>>(p32.data_ptr<float>(), g, out, tokens, padded, compact);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {result, halo};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("backward", &backward); m.def("backward_packed", &backward_packed);
  m.def("backward_packed_halo", &backward_packed_halo);
}
