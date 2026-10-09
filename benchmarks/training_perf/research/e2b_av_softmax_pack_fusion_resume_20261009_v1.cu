// Experimental SM89 softmax + AV packing. No GEMM or backward changes.
// The row arithmetic is copied from window_softmax.cu; see PYTORCH-LICENSE.txt.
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

__global__ void packed_forward_av(const __nv_bfloat16* scores, const __nv_bfloat16* mask,
                                  const __nv_bfloat16* value, float* p32,
                                  __nv_bfloat16* probability, __nv_bfloat16* halo_values,
                                  int padded, int tokens, int width,
                                  int64_t sequence_stride, int64_t feature_stride) {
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
  const int av_origin = max(0, (query / 64) * 64 - 576);
  if (threadIdx.x < 577) {
    const int i = threadIdx.x, col = origin + i;
    const float p = col >= 0 && col < tokens ? expf(masked(scores, mask, row, i, padded) - maximum) / total : 0.f;
    p32[row * 577 + i] = p;
    const int mapped = origin + i - av_origin;
    if (query < tokens && mapped >= 0 && mapped < width)
      probability[row * width + mapped] = __float2bfloat16_rn(p);
  }
  if (threadIdx.x < width) {
    const int local = av_origin + threadIdx.x - origin;
    if (query >= tokens || local < 0 || local >= 577)
      probability[row * width + threadIdx.x] = __float2bfloat16_rn(0.f);
  }
  // The 64 row blocks partition the value tile. Padded query rows still copy.
  for (int i = (query % 64) * 1024 + threadIdx.x; i < width * 256; i += 64 * 1024) {
    const int feature = i % 256, column = i / 256, key = av_origin + column;
    halo_values[(row / 64) * width * 256 + i] =
      key < tokens ? value[key * sequence_stride + feature * feature_stride]
                   : __float2bfloat16_rn(0.f);
  }
}

std::vector<torch::Tensor> forward_av(torch::Tensor scores, torch::Tensor mask,
                                     torch::Tensor value, int64_t tokens) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && value.is_cuda());
  TORCH_CHECK(scores.device() == mask.device() && scores.device() == value.device());
  TORCH_CHECK(scores.scalar_type() == at::kBFloat16 && mask.scalar_type() == at::kBFloat16
              && value.scalar_type() == at::kBFloat16);
  TORCH_CHECK(scores.is_contiguous() && mask.is_contiguous() && scores.dim() == 5 && value.dim() == 4);
  const int blocks = (tokens + 63) / 64, padded = blocks * 64, width = 640 + tokens % 64;
  TORCH_CHECK(tokens > 7168 && tokens <= 8192 && scores.size(0) == 1 && scores.size(1) == 8
              && scores.size(2) == blocks && scores.size(3) == 64 && scores.size(4) == 577);
  TORCH_CHECK(mask.numel() == padded * 577);
  TORCH_CHECK(value.size(0) == 1 && value.size(1) == 1 && value.size(2) == tokens && value.size(3) == 256);
  const c10::cuda::CUDAGuard guard(scores.device());
  const auto* properties = at::cuda::getDeviceProperties(scores.get_device());
  TORCH_CHECK(properties->major == 8 && properties->minor == 9, "This experiment targets SM89 only");
  auto p32 = torch::empty_like(scores, scores.options().dtype(at::kFloat));
  auto probability = torch::empty({1, 8, blocks, 64, width}, value.options());
  auto values = torch::empty({1, 8, blocks, width, 256}, value.options());
  packed_forward_av<<<scores.numel() / 577, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
    reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr<at::BFloat16>()),
    reinterpret_cast<const __nv_bfloat16*>(mask.data_ptr<at::BFloat16>()),
    reinterpret_cast<const __nv_bfloat16*>(value.data_ptr<at::BFloat16>()), p32.data_ptr<float>(),
    reinterpret_cast<__nv_bfloat16*>(probability.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(values.data_ptr<at::BFloat16>()), padded, tokens, width,
    value.stride(2), value.stride(3));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {p32, probability, values};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward_av", &forward_av); }
