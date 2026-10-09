#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

// Read contiguous key columns, then transpose the tile into contiguous packed
// query columns. The same launch stages each interleaved operand element once.
__global__ void pack(const __nv_bfloat16* matrix, const __nv_bfloat16* operand,
                     __nv_bfloat16* weights, __nv_bfloat16* padded,
                     int tokens, int blocks, int width, int padded_tokens) {
  __shared__ __nv_bfloat16 tile[32][65];
  int query_tiles = (width + 31) / 32;
  int query_tile = blockIdx.x % query_tiles;
  int batch = blockIdx.x / query_tiles;
  int head = batch / blocks, origin = (batch % blocks) * 64;
  for (int row = threadIdx.y; row < 32; row += 8) {
    int query_offset = query_tile * 32 + row, query = origin + query_offset;
    for (int column = threadIdx.x; column < 64; column += 32) {
      int key = origin + column;
      tile[row][column] = query_offset < width && query < tokens && key < tokens
        ? matrix[(int64_t(head) * tokens + query) * tokens + key]
        : __float2bfloat16_rn(0.f);
    }
  }
  __syncthreads();
  int query_offset = query_tile * 32 + threadIdx.x;
  if (query_offset < width) {
    for (int key_offset = threadIdx.y; key_offset < 64; key_offset += 8)
      weights[(int64_t(batch) * 64 + key_offset) * width + query_offset]
        = tile[threadIdx.x][key_offset];
  }
  int64_t i = int64_t(blockIdx.x) * 256 + threadIdx.y * 32 + threadIdx.x;
  int64_t stride = int64_t(gridDim.x) * 256;
  for (; i < int64_t(padded_tokens) * 8 * 256; i += stride)
    padded[i] = i < int64_t(tokens) * 8 * 256 ? operand[i] : __float2bfloat16_rn(0.f);
}

__global__ void pointers(const __nv_bfloat16* weights, const __nv_bfloat16* padded,
                         __nv_bfloat16* output, int64_t* array, int blocks,
                         int width, int output_tokens, bool key_gradient) {
  int batch = blockIdx.x * blockDim.x + threadIdx.x, batches = 8 * blocks;
  if (batch >= batches) return;
  int head = batch / blocks, origin = (batch % blocks) * 64;
  const __nv_bfloat16* a = weights + int64_t(batch) * 64 * width;
  const __nv_bfloat16* b = padded + int64_t(origin) * 2048 + head * 256;
  __nv_bfloat16* c = key_gradient
    ? output + int64_t(head) * 256 * output_tokens + origin
    : output + (int64_t(head) * output_tokens + origin) * 256;
  array[batch] = reinterpret_cast<int64_t>(key_gradient ? a : b);
  array[batches + batch] = reinterpret_cast<int64_t>(key_gradient ? b : a);
  array[2 * batches + batch] = reinterpret_cast<int64_t>(c);
}

torch::Tensor gradient(torch::Tensor matrix, torch::Tensor operand, bool key_gradient) {
  TORCH_CHECK(matrix.is_cuda() && operand.is_cuda() && matrix.device() == operand.device());
  TORCH_CHECK(matrix.scalar_type() == at::kBFloat16 && operand.scalar_type() == at::kBFloat16);
  TORCH_CHECK(matrix.dim() == 3 && matrix.size(0) == 8 && matrix.size(1) == matrix.size(2));
  int tokens = matrix.size(1), width = 577, blocks = (tokens + 63) / 64;
  int batches = 8 * blocks, output_tokens = blocks * 64, padded_tokens = output_tokens + width;
  TORCH_CHECK(tokens > 7168 && tokens <= 8192 && matrix.is_contiguous());
  TORCH_CHECK(operand.sizes() == at::IntArrayRef({8, tokens, 256}));
  TORCH_CHECK(operand.strides() == at::IntArrayRef({256, 2048, 1}));
  const c10::cuda::CUDAGuard guard(matrix.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 8 && properties->minor == 9, "Only the prepared SM89 component is admitted");
  auto weights = torch::empty({8, blocks, 64, width}, matrix.options());
  auto padded = torch::empty({padded_tokens, 8, 256}, matrix.options());
  auto output = key_gradient ? torch::empty({8, 256, output_tokens}, matrix.options())
                            : torch::empty({8, output_tokens, 256}, matrix.options());
  auto array = torch::empty({3, batches}, matrix.options().dtype(at::kLong));
  auto ptr = [](torch::Tensor t) {return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>());};
  auto stream = at::cuda::getCurrentCUDAStream();
  pack<<<batches * ((width + 31) / 32), dim3(32, 8), 0, stream>>>(ptr(matrix), ptr(operand),
    ptr(weights), ptr(padded), tokens, blocks, width, padded_tokens);
  pointers<<<(batches + 255) / 256, 256, 0, stream>>>(ptr(weights), ptr(padded), ptr(output),
    array.data_ptr<int64_t>(), blocks, width, output_tokens, key_gradient);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto handle = at::cuda::getCurrentCUDABlasHandle();
  cublasMath_t previous;
  TORCH_CHECK(cublasGetMathMode(handle, &previous) == CUBLAS_STATUS_SUCCESS);
  TORCH_CHECK(cublasSetMathMode(handle, static_cast<cublasMath_t>(CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)) == CUBLAS_STATUS_SUCCESS);
  float alpha = 1.f, beta = 0.f;
  auto status = cublasGemmBatchedEx(handle,
    key_gradient ? CUBLAS_OP_T : CUBLAS_OP_N, key_gradient ? CUBLAS_OP_T : CUBLAS_OP_N,
    key_gradient ? 64 : 256, key_gradient ? 256 : 64, width,
    &alpha, reinterpret_cast<const void* const*>(array.data_ptr<int64_t>()), CUDA_R_16BF, key_gradient ? width : 2048,
    reinterpret_cast<const void* const*>(array.data_ptr<int64_t>() + batches), CUDA_R_16BF, key_gradient ? 2048 : width,
    &beta, reinterpret_cast<void* const*>(array.data_ptr<int64_t>() + 2 * batches), CUDA_R_16BF, key_gradient ? output_tokens : 256,
    batches, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  auto restore = cublasSetMathMode(handle, previous);
  TORCH_CHECK(restore == CUBLAS_STATUS_SUCCESS, "cuBLAS math-mode restore failed");
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasGemmBatchedEx status ", int(status));
  return key_gradient ? output.transpose(1, 2).slice(1, 0, tokens) : output.slice(1, 0, tokens);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {m.def("gradient", &gradient);}
