// Packed local softmax with the full reference row's reduction order.
// Adapted reduction algorithm from the installed PyTorch SoftMax.cu;
// see PYTORCH-LICENSE.txt. This candidate targets the pinned E2B 8k workload.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/block_reduce.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cfloat>

struct Sum {
  __device__ __forceinline__ float combine(float a, float b) const { return a + b; }
  __device__ __forceinline__ float warp_shfl_down(float v, int o) const { return __shfl_down_sync(0xffffffff, v, o); }
};
struct Max {
  __device__ __forceinline__ float combine(float a, float b) const { return a < b ? b : a; }
  __device__ __forceinline__ float warp_shfl_down(float v, int o) const { return __shfl_down_sync(0xffffffff, v, o); }
};

__device__ __forceinline__ float masked(const __nv_bfloat16* s, const __nv_bfloat16* mask, int64_t row, int i, int padded) {
  return __bfloat162float(__float2bfloat16_rn(__bfloat162float(s[row * 577 + i]) + __bfloat162float(mask[(row % padded) * 577 + i])));
}

__global__ void packed_forward(const __nv_bfloat16* scores, const __nv_bfloat16* mask,
                                float* p32, __nv_bfloat16* p16, int padded, int tokens) {
  __shared__ float reduction[32];
  const int64_t row = blockIdx.x;
  const int query = row % padded, origin = (query / 64) * 64 - 512;
  float values[8], maximum = -FLT_MAX;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    int col = threadIdx.x + j * 1024;
    if (col < tokens) {
      const int i = col - origin;
      values[j] = i >= 0 && i < 577 ? masked(scores, mask, row, i, padded) : -FLT_MAX;
      maximum = maximum < values[j] ? values[j] : maximum;
    }
  }
  float v = at::native::cuda_utils::BlockReduce<float, Max>(maximum, Max(), -FLT_MAX, reduction);
  if (threadIdx.x == 0) reduction[0] = v;
  __syncthreads(); maximum = reduction[0];
  float total = 0.f;
  #pragma unroll
  for (int j = 0; j < 8; ++j)
    if (threadIdx.x + j * 1024 < tokens) total += expf(values[j] - maximum);
  v = at::native::cuda_utils::BlockReduce<float, Sum>(total, Sum(), 0.f, reduction);
  if (threadIdx.x == 0) reduction[0] = v;
  __syncthreads(); total = reduction[0];
  if (threadIdx.x < 577) {
    const int i = threadIdx.x, col = origin + i;
    const float p = col >= 0 && col < tokens ? expf(masked(scores, mask, row, i, padded) - maximum) / total : 0.f;
    p32[row * 577 + i] = p;
    p16[row * 577 + i] = __float2bfloat16_rn(p);
  }
}

std::vector<torch::Tensor> forward(torch::Tensor scores, torch::Tensor mask, int64_t tokens) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && scores.device() == mask.device());
  TORCH_CHECK(scores.scalar_type() == at::kBFloat16 && mask.scalar_type() == at::kBFloat16);
  TORCH_CHECK(scores.is_contiguous() && mask.is_contiguous() && scores.dim() == 5);
  TORCH_CHECK(scores.size(0) == 1 && scores.size(1) == 8 && scores.size(3) == 64 && scores.size(4) == 577);
  const int padded = scores.size(2) * 64;
  TORCH_CHECK(tokens > 7168 && tokens <= 8192 && padded == ((tokens + 63) / 64) * 64);
  TORCH_CHECK(mask.numel() == padded * 577);
  const c10::cuda::CUDAGuard guard(scores.device());
  auto p32 = torch::empty_like(scores, scores.options().dtype(at::kFloat));
  auto p16 = torch::empty_like(scores);
  packed_forward<<<scores.numel() / 577, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
    reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr<at::BFloat16>()),
    reinterpret_cast<const __nv_bfloat16*>(mask.data_ptr<at::BFloat16>()),
    p32.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(p16.data_ptr<at::BFloat16>()), padded, tokens);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {p32, p16};
}

__global__ void unpack_kernel(const float* packed, float* full, __nv_bfloat16* half,
                               int64_t elements, int padded, int tokens) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements) return;
  const int64_t row = i / 577;
  const int q = row % padded, head = row / padded;
  const int key = (q / 64) * 64 - 512 + i % 577;
  if (q < tokens && key >= 0 && key < tokens) {
    const int64_t out = (head * tokens + q) * tokens + key;
    if (full) full[out] = packed[i];
    half[out] = __float2bfloat16_rn(packed[i]);
  }
}

std::vector<torch::Tensor> unpack(torch::Tensor p32, int64_t tokens) {
  TORCH_CHECK(p32.is_cuda() && p32.scalar_type() == at::kFloat && p32.is_contiguous() && p32.dim() == 5);
  const int padded = p32.size(2) * 64;
  TORCH_CHECK(p32.size(0) == 1 && p32.size(1) == 8 && p32.size(3) == 64 && p32.size(4) == 577);
  TORCH_CHECK(tokens > 7168 && tokens <= padded && padded == ((tokens + 63) / 64) * 64);
  const c10::cuda::CUDAGuard guard(p32.device());
  auto full = torch::zeros({1, 8, tokens, tokens}, p32.options());
  auto half = torch::zeros_like(full, full.options().dtype(at::kBFloat16));
  unpack_kernel<<<(p32.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
    p32.data_ptr<float>(), full.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(half.data_ptr<at::BFloat16>()),
    p32.numel(), padded, tokens);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {full, half};
}

torch::Tensor unpack_half(torch::Tensor p32, int64_t tokens) {
  TORCH_CHECK(p32.is_cuda() && p32.scalar_type() == at::kFloat && p32.is_contiguous() && p32.dim() == 5);
  const int padded = p32.size(2) * 64;
  TORCH_CHECK(p32.size(0) == 1 && p32.size(1) == 8 && p32.size(3) == 64 && p32.size(4) == 577);
  TORCH_CHECK(tokens > 7168 && tokens <= padded && padded == ((tokens + 63) / 64) * 64);
  const c10::cuda::CUDAGuard guard(p32.device());
  auto half = torch::zeros({1, 8, tokens, tokens}, p32.options().dtype(at::kBFloat16));
  unpack_kernel<<<(p32.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
    p32.data_ptr<float>(), nullptr, reinterpret_cast<__nv_bfloat16*>(half.data_ptr<at::BFloat16>()),
    p32.numel(), padded, tokens);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return half;
}

// AV keeps the original K residue and a globally aligned, clamped halo64.
// Two real-vector probes qualify this layout; full SFT remains a separate gate.
__global__ void pack_av_kernel(const float* packed, const __nv_bfloat16* value,
                                __nv_bfloat16* probability, __nv_bfloat16* values,
                                int64_t probability_elements, int64_t value_elements,
                                int blocks, int width, int tokens, int64_t sequence_stride,
                                int64_t feature_stride) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < probability_elements) {
    const int column = i % width;
    const int64_t row = i / width;
    const int query = row % (blocks * 64), block = query / 64;
    const int old_origin = block * 64 - 512, origin = max(0, block * 64 - 576);
    const int local = origin + column - old_origin;
    probability[i] = __float2bfloat16_rn(query < tokens && local >= 0 && local < 577
                                      ? packed[row * 577 + local] : 0.f);
  }
  if (i < value_elements) {
    const int feature = i % 256, column = (i / 256) % width;
    const int block = (i / (256 * width)) % blocks;
    const int key = max(0, block * 64 - 576) + column;
    values[i] = key < tokens ? value[key * sequence_stride + feature * feature_stride]
                            : __float2bfloat16_rn(0.f);
  }
}

std::vector<torch::Tensor> pack_av(torch::Tensor p32, torch::Tensor value, int64_t tokens) {
  TORCH_CHECK(p32.is_cuda() && value.is_cuda() && p32.device() == value.device());
  TORCH_CHECK(p32.scalar_type() == at::kFloat && value.scalar_type() == at::kBFloat16);
  TORCH_CHECK(p32.is_contiguous() && p32.dim() == 5 && value.dim() == 4);
  const int blocks = (tokens + 63) / 64, width = 640 + tokens % 64;
  TORCH_CHECK(tokens > 7168 && tokens <= 8192 && p32.size(0) == 1 && p32.size(1) == 8
              && p32.size(2) == blocks && p32.size(3) == 64 && p32.size(4) == 577);
  TORCH_CHECK(value.size(0) == 1 && value.size(1) == 1 && value.size(2) == tokens && value.size(3) == 256);
  const c10::cuda::CUDAGuard guard(p32.device());
  auto probability = torch::empty({1, 8, blocks, 64, width}, value.options());
  auto values = torch::empty({1, 8, blocks, width, 256}, value.options());
  pack_av_kernel<<<(values.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
    p32.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(value.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(probability.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(values.data_ptr<at::BFloat16>()), probability.numel(), values.numel(),
    blocks, width, tokens, value.stride(2), value.stride(3));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {probability, values};
}

torch::Tensor pack_halo_values(torch::Tensor value, int64_t tokens) {
  TORCH_CHECK(value.is_cuda() && value.scalar_type() == at::kBFloat16 && value.dim() == 4);
  TORCH_CHECK(tokens > 7168 && tokens <= 8192 && value.size(0) == 1 && value.size(1) == 1
              && value.size(2) == tokens && value.size(3) == 256);
  const c10::cuda::CUDAGuard guard(value.device());
  const int blocks = (tokens + 63) / 64, width = 640 + tokens % 64;
  auto values = torch::empty({1, 8, blocks, width, 256}, value.options());
  pack_av_kernel<<<(values.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
    nullptr, reinterpret_cast<const __nv_bfloat16*>(value.data_ptr<at::BFloat16>()), nullptr,
    reinterpret_cast<__nv_bfloat16*>(values.data_ptr<at::BFloat16>()), 0, values.numel(),
    blocks, width, tokens, value.stride(2), value.stride(3));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return values;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward); m.def("unpack", &unpack); m.def("unpack_half", &unpack_half);
  m.def("pack_av", &pack_av);
  m.def("pack_halo_values", &pack_halo_values);
}
