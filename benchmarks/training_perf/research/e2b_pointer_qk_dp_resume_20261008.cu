#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

// Preserve the original left512/tail+1 shared K/V padding and zero query
// tails, without repeating the overlapping K/V tiles across eight heads.
__global__ void pad_inputs(const __nv_bfloat16* operand, const __nv_bfloat16* shared,
                           __nv_bfloat16* padded_operand, __nv_bfloat16* padded_shared,
                           int tokens, int padded_tokens) {
  int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < int64_t(padded_tokens) * 2048)
    padded_operand[index] = index < int64_t(tokens) * 2048 ? operand[index] : __float2bfloat16_rn(0.f);
  if (index < int64_t(padded_tokens + 513) * 256) {
    int64_t original = index - int64_t(512) * 256;
    padded_shared[index] = original >= 0 && original < int64_t(tokens) * 256
      ? shared[original] : __float2bfloat16_rn(0.f);
  }
}

__global__ void product_pointers(const __nv_bfloat16* operand, const __nv_bfloat16* shared,
                                 __nv_bfloat16* output, int64_t* array, int blocks) {
  int batch = blockIdx.x * blockDim.x + threadIdx.x, batches = 8 * blocks;
  if (batch >= batches) return;
  int head = batch / blocks, origin = (batch % blocks) * 64;
  // Row O[64,256] @ KV.T[256,577] becomes column KV[577,256] @ O.T.
  array[batch] = reinterpret_cast<int64_t>(shared + int64_t(origin) * 256);
  array[batches + batch] = reinterpret_cast<int64_t>(operand + int64_t(origin) * 2048 + head * 256);
  array[2 * batches + batch] = reinterpret_cast<int64_t>(output + int64_t(batch) * 64 * 577);
}

torch::Tensor product(torch::Tensor operand, torch::Tensor shared, int64_t tokens) {
  TORCH_CHECK(operand.is_cuda() && shared.is_cuda() && operand.device() == shared.device());
  TORCH_CHECK(operand.scalar_type() == at::kBFloat16 && shared.scalar_type() == at::kBFloat16);
  TORCH_CHECK(tokens > 7168 && tokens <= 8192);
  TORCH_CHECK(operand.sizes() == at::IntArrayRef({8, tokens, 256}));
  TORCH_CHECK(operand.strides() == at::IntArrayRef({256, 2048, 1}));
  TORCH_CHECK(shared.sizes() == at::IntArrayRef({1, 1, tokens, 256}) && shared.is_contiguous());
  const c10::cuda::CUDAGuard guard(operand.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 8 && properties->minor == 9, "Only the prepared SM89 finite-local component is admitted");
  int blocks = (tokens + 63) / 64, padded_tokens = blocks * 64, batches = 8 * blocks;
  auto padded_operand = torch::empty({padded_tokens, 8, 256}, operand.options());
  auto padded_shared = torch::empty({padded_tokens + 513, 256}, shared.options());
  auto output = torch::empty({1, 8, blocks, 64, 577}, operand.options());
  auto array = torch::empty({3, batches}, operand.options().dtype(at::kLong));
  auto ptr = [](torch::Tensor tensor) {return reinterpret_cast<__nv_bfloat16*>(tensor.data_ptr<at::BFloat16>());};
  auto stream = at::cuda::getCurrentCUDAStream();
  pad_inputs<<<(int64_t(padded_tokens) * 2048 + 255) / 256, 256, 0, stream>>>(
    ptr(operand), ptr(shared), ptr(padded_operand), ptr(padded_shared), tokens, padded_tokens);
  product_pointers<<<(batches + 255) / 256, 256, 0, stream>>>(
    ptr(padded_operand), ptr(padded_shared), ptr(output), array.data_ptr<int64_t>(), blocks);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto handle = at::cuda::getCurrentCUDABlasHandle();
  cublasMath_t previous;
  TORCH_CHECK(cublasGetMathMode(handle, &previous) == CUBLAS_STATUS_SUCCESS);
  TORCH_CHECK(cublasSetMathMode(handle, static_cast<cublasMath_t>(CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)) == CUBLAS_STATUS_SUCCESS);
  float alpha = 1.f, beta = 0.f;
  auto status = cublasGemmBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 577, 64, 256, &alpha,
    reinterpret_cast<const void* const*>(array.data_ptr<int64_t>()), CUDA_R_16BF, 256,
    reinterpret_cast<const void* const*>(array.data_ptr<int64_t>() + batches), CUDA_R_16BF, 2048,
    &beta, reinterpret_cast<void* const*>(array.data_ptr<int64_t>() + 2 * batches), CUDA_R_16BF, 577,
    batches, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  auto restore = cublasSetMathMode(handle, previous);
  TORCH_CHECK(restore == CUBLAS_STATUS_SUCCESS, "cuBLAS math-mode restore failed");
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasGemmBatchedEx status ", int(status));
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {module.def("product", &product);}
