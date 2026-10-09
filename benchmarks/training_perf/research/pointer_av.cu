#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

__global__ void pack(const float* p, const __nv_bfloat16* v, __nv_bfloat16* a,
                     __nv_bfloat16* padded, int64_t size, int blocks, int width, int tokens) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size) {
    int column = i % width;
    int64_t row = i / width;
    int query = row % (blocks * 64), block = query / 64;
    int local = max(0, block * 64 - 576) + column - (block * 64 - 512);
    a[i] = __float2bfloat16_rn(query < tokens && local >= 0 && local < 577
                              ? p[row * 577 + local] : 0.f);
  }
  if (i < int64_t(tokens + 64) * 256)
    padded[i] = i < int64_t(tokens) * 256 ? v[i] : __float2bfloat16_rn(0.f);
}

__global__ void pointers(const __nv_bfloat16* p, const __nv_bfloat16* v,
                         __nv_bfloat16* out, int64_t* array, int blocks, int width) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int batches = 8 * blocks;
  if (i < batches) {
    int origin = max(0, (i % blocks) * 64 - 576);
    array[i] = reinterpret_cast<int64_t>(v + origin * 256);
    array[batches + i] = reinterpret_cast<int64_t>(p + int64_t(i) * 64 * width);
    array[2 * batches + i] = reinterpret_cast<int64_t>(out + int64_t(i) * 64 * 256);
  }
}

torch::Tensor forward(torch::Tensor p32, torch::Tensor value, int64_t tokens) {
  TORCH_CHECK(p32.is_cuda() && value.is_cuda() && p32.device() == value.device());
  TORCH_CHECK(p32.scalar_type() == at::kFloat && value.scalar_type() == at::kBFloat16);
  TORCH_CHECK(tokens > 7168 && tokens <= 8192 && p32.is_contiguous() && value.is_contiguous());
  int blocks = (tokens + 63) / 64, width = 640 + tokens % 64, batches = 8 * blocks;
  TORCH_CHECK(p32.sizes() == at::IntArrayRef({1, 8, blocks, 64, 577}));
  TORCH_CHECK(value.sizes() == at::IntArrayRef({1, 1, tokens, 256}));
  const c10::cuda::CUDAGuard guard(value.device());
  auto probability = torch::empty({1, 8, blocks, 64, width}, value.options());
  auto padded = torch::empty({tokens + 64, 256}, value.options());
  auto output = torch::empty({1, 8, blocks, 64, 256}, value.options());
  auto array = torch::empty({3, batches}, value.options().dtype(at::kLong));
  auto ptr = [](torch::Tensor t) {return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>());};
  auto stream = at::cuda::getCurrentCUDAStream();
  pack<<<(probability.numel() + 255) / 256, 256, 0, stream>>>(p32.data_ptr<float>(), ptr(value),
    ptr(probability), ptr(padded), probability.numel(), blocks, width, tokens);
  pointers<<<(batches + 255) / 256, 256, 0, stream>>>(ptr(probability), ptr(padded), ptr(output),
    array.data_ptr<int64_t>(), blocks, width);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto handle = at::cuda::getCurrentCUDABlasHandle();
  cublasMath_t previous;
  TORCH_CHECK(cublasGetMathMode(handle, &previous) == CUBLAS_STATUS_SUCCESS);
  TORCH_CHECK(cublasSetMathMode(handle, static_cast<cublasMath_t>(CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)) == CUBLAS_STATUS_SUCCESS);
  float alpha = 1.f, beta = 0.f;
  auto status = cublasGemmBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, 256, 64, width,
    &alpha, reinterpret_cast<const void* const*>(array.data_ptr<int64_t>()), CUDA_R_16BF, 256,
    reinterpret_cast<const void* const*>(array.data_ptr<int64_t>() + batches), CUDA_R_16BF, width,
    &beta, reinterpret_cast<void* const*>(array.data_ptr<int64_t>() + 2 * batches), CUDA_R_16BF, 256,
    batches, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  TORCH_CHECK(cublasSetMathMode(handle, previous) == CUBLAS_STATUS_SUCCESS);
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasGemmBatchedEx status ", int(status));
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {m.def("forward", &forward);}
