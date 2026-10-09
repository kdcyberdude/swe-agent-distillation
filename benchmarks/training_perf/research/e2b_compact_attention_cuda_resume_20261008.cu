#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

torch::Tensor compact_backward(torch::Tensor p32, torch::Tensor packed_dP, int64_t tokens);

// Transpose compact query/key tiles into the proven key-block GEMM weights.
// The same launch pads the original interleaved Q/gY storage exactly once.
template<bool KeyGradient>
__global__ void kv_pack(const float* probability, const __nv_bfloat16* score_gradient,
                        const __nv_bfloat16* operand, __nv_bfloat16* weights,
                        __nv_bfloat16* padded, int tokens, int blocks,
                        int source_width, int padded_tokens) {
  __shared__ __nv_bfloat16 tile[32][65];
  constexpr int width = 577, query_tiles = (width + 31) / 32;
  int query_tile = blockIdx.x % query_tiles, batch = blockIdx.x / query_tiles;
  int head = batch / blocks, origin = (batch % blocks) * 64;
  for (int row = threadIdx.y; row < 32; row += 8) {
    int query_offset = query_tile * 32 + row, query = origin + query_offset;
    int source_origin = KeyGradient ? max(0, (query / 64) * 64 - 576) : (query / 64) * 64 - 512;
    for (int column = threadIdx.x; column < 64; column += 32) {
      int key = origin + column, local = key - source_origin;
      __nv_bfloat16 value = __float2bfloat16_rn(0.f);
      if (query_offset < width && query < tokens && key < tokens && local >= 0 && local < source_width) {
        int64_t index = (int64_t(head) * blocks * 64 + query) * source_width + local;
        if constexpr (KeyGradient) value = score_gradient[index];
        else value = __float2bfloat16_rn(probability[index]);
      }
      tile[row][column] = value;
    }
  }
  __syncthreads();
  int query_offset = query_tile * 32 + threadIdx.x;
  if (query_offset < width)
    for (int key_offset = threadIdx.y; key_offset < 64; key_offset += 8)
      weights[(int64_t(batch) * 64 + key_offset) * width + query_offset] = tile[threadIdx.x][key_offset];
  int64_t index = int64_t(blockIdx.x) * 256 + threadIdx.y * 32 + threadIdx.x;
  for (; index < int64_t(padded_tokens) * 2048; index += int64_t(gridDim.x) * 256)
    padded[index] = index < int64_t(tokens) * 2048 ? operand[index] : __float2bfloat16_rn(0.f);
}

__global__ void kv_pointers(const __nv_bfloat16* weights, const __nv_bfloat16* padded,
                            __nv_bfloat16* output, int64_t* array, int blocks,
                            int output_tokens, bool key_gradient) {
  int batch = blockIdx.x * blockDim.x + threadIdx.x, batches = 8 * blocks;
  if (batch >= batches) return;
  int head = batch / blocks, origin = (batch % blocks) * 64;
  const auto* a = weights + int64_t(batch) * 64 * 577;
  const auto* b = padded + int64_t(origin) * 2048 + head * 256;
  auto* c = key_gradient ? output + int64_t(head) * 256 * output_tokens + origin
                        : output + (int64_t(head) * output_tokens + origin) * 256;
  array[batch] = reinterpret_cast<int64_t>(key_gradient ? a : b);
  array[batches + batch] = reinterpret_cast<int64_t>(key_gradient ? b : a);
  array[2 * batches + batch] = reinterpret_cast<int64_t>(c);
}

__global__ void pad_key(const __nv_bfloat16* key, __nv_bfloat16* padded, int tokens) {
  int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < int64_t(tokens + 64) * 256)
    padded[index] = index < int64_t(tokens) * 256 ? key[index] : __float2bfloat16_rn(0.f);
}

__global__ void query_pointers(const __nv_bfloat16* halo, const __nv_bfloat16* padded,
                               __nv_bfloat16* output, int64_t* array, int blocks, int width) {
  int batch = blockIdx.x * blockDim.x + threadIdx.x, batches = 8 * blocks;
  if (batch >= batches) return;
  int origin = max(0, (batch % blocks) * 64 - 576);
  array[batch] = reinterpret_cast<int64_t>(padded + int64_t(origin) * 256);
  array[batches + batch] = reinterpret_cast<int64_t>(halo + int64_t(batch) * 64 * width);
  array[2 * batches + batch] = reinterpret_cast<int64_t>(output + int64_t(batch) * 64 * 256);
}

static __nv_bfloat16* ptr(torch::Tensor tensor) {
  return reinterpret_cast<__nv_bfloat16*>(tensor.data_ptr<at::BFloat16>());
}

static void admit(torch::Tensor compact, torch::Tensor operand, int64_t tokens, int width) {
  TORCH_CHECK(compact.is_cuda() && operand.is_cuda() && compact.device() == operand.device());
  TORCH_CHECK(tokens > 7168 && tokens <= 8192 && compact.is_contiguous());
  TORCH_CHECK(compact.sizes() == at::IntArrayRef({1, 8, (tokens + 63) / 64, 64, width}));
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 8 && properties->minor == 9, "Only the prepared SM89 finite-local component is admitted");
}

static void gemm(torch::Tensor array, cublasOperation_t op_a, cublasOperation_t op_b,
                 int m, int n, int k, int lda, int ldb, int ldc, int batches) {
  auto handle = at::cuda::getCurrentCUDABlasHandle();
  cublasMath_t previous;
  TORCH_CHECK(cublasGetMathMode(handle, &previous) == CUBLAS_STATUS_SUCCESS);
  TORCH_CHECK(cublasSetMathMode(handle, static_cast<cublasMath_t>(CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)) == CUBLAS_STATUS_SUCCESS);
  float alpha = 1.f, beta = 0.f;
  auto status = cublasGemmBatchedEx(handle, op_a, op_b, m, n, k, &alpha,
    reinterpret_cast<const void* const*>(array.data_ptr<int64_t>()), CUDA_R_16BF, lda,
    reinterpret_cast<const void* const*>(array.data_ptr<int64_t>() + batches), CUDA_R_16BF, ldb,
    &beta, reinterpret_cast<void* const*>(array.data_ptr<int64_t>() + 2 * batches), CUDA_R_16BF, ldc,
    batches, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  auto restore = cublasSetMathMode(handle, previous);
  TORCH_CHECK(restore == CUBLAS_STATUS_SUCCESS, "cuBLAS math-mode restore failed");
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasGemmBatchedEx status ", int(status));
}

torch::Tensor kv_gradient(torch::Tensor compact, torch::Tensor operand, int64_t tokens, bool key_gradient) {
  TORCH_CHECK(compact.is_cuda() && operand.is_cuda());
  const c10::cuda::CUDAGuard guard(compact.device());
  int blocks = (tokens + 63) / 64, output_tokens = blocks * 64, width = key_gradient ? 640 + tokens % 64 : 577;
  admit(compact, operand, tokens, width);
  TORCH_CHECK(compact.scalar_type() == (key_gradient ? at::kBFloat16 : at::kFloat));
  TORCH_CHECK(operand.scalar_type() == at::kBFloat16 && operand.sizes() == at::IntArrayRef({8, tokens, 256}));
  TORCH_CHECK(operand.strides() == at::IntArrayRef({256, 2048, 1}));
  auto weights = torch::empty({8, blocks, 64, 577}, operand.options());
  auto padded = torch::empty({output_tokens + 577, 8, 256}, operand.options());
  auto output = key_gradient ? torch::empty({8, 256, output_tokens}, operand.options())
                            : torch::empty({8, output_tokens, 256}, operand.options());
  int batches = 8 * blocks;
  auto array = torch::empty({3, batches}, operand.options().dtype(at::kLong));
  auto stream = at::cuda::getCurrentCUDAStream();
  if (key_gradient)
    kv_pack<true><<<batches * 19, dim3(32, 8), 0, stream>>>(nullptr, ptr(compact), ptr(operand), ptr(weights), ptr(padded), tokens, blocks, width, output_tokens + 577);
  else
    kv_pack<false><<<batches * 19, dim3(32, 8), 0, stream>>>(compact.data_ptr<float>(), nullptr, ptr(operand), ptr(weights), ptr(padded), tokens, blocks, width, output_tokens + 577);
  kv_pointers<<<(batches + 255) / 256, 256, 0, stream>>>(ptr(weights), ptr(padded), ptr(output), array.data_ptr<int64_t>(), blocks, output_tokens, key_gradient);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  gemm(array, key_gradient ? CUBLAS_OP_T : CUBLAS_OP_N, key_gradient ? CUBLAS_OP_T : CUBLAS_OP_N,
       key_gradient ? 64 : 256, key_gradient ? 256 : 64, 577,
       key_gradient ? 577 : 2048, key_gradient ? 2048 : 577, key_gradient ? output_tokens : 256, batches);
  return key_gradient ? output.transpose(1, 2).slice(1, 0, tokens) : output.slice(1, 0, tokens);
}

torch::Tensor query_gradient(torch::Tensor halo, torch::Tensor key, int64_t tokens) {
  TORCH_CHECK(halo.is_cuda() && key.is_cuda());
  const c10::cuda::CUDAGuard guard(halo.device());
  int blocks = (tokens + 63) / 64, width = 640 + tokens % 64, batches = 8 * blocks;
  admit(halo, key, tokens, width);
  TORCH_CHECK(halo.scalar_type() == at::kBFloat16 && key.scalar_type() == at::kBFloat16);
  TORCH_CHECK(key.is_contiguous() && key.sizes() == at::IntArrayRef({1, 1, tokens, 256}));
  auto padded = torch::empty({tokens + 64, 256}, key.options());
  auto output = torch::empty({1, 8, blocks * 64, 256}, key.options());
  auto array = torch::empty({3, batches}, key.options().dtype(at::kLong));
  auto stream = at::cuda::getCurrentCUDAStream();
  pad_key<<<((tokens + 64) * 256 + 255) / 256, 256, 0, stream>>>(ptr(key), ptr(padded), tokens);
  query_pointers<<<(batches + 255) / 256, 256, 0, stream>>>(ptr(halo), ptr(padded), ptr(output), array.data_ptr<int64_t>(), blocks, width);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  gemm(array, CUBLAS_OP_N, CUBLAS_OP_N, 256, 64, width, 256, width, 256, batches);
  return output.slice(2, 0, tokens);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("compact_backward", &compact_backward);
  module.def("kv_gradient", &kv_gradient);
  module.def("query_gradient", &query_gradient);
}
