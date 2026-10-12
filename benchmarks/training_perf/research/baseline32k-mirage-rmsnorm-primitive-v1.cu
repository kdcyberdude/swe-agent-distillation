// Mirage MPK task adaptation; original Apache-2.0 notices follow.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
constexpr int NUM_THREADS = 128;
constexpr int NUM_THREADS_PER_WARP = 32;
constexpr int NUM_WARPS = 4;
/* Copyright 2025 CMU
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <cstdint>
#pragma once
namespace kernel {

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
#define CP_ASYNC_SM80_ENABLED
#endif

// cp async

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(CP_ASYNC_SM80_ENABLED)
  if constexpr (N == 0) {
    asm volatile("cp.async.wait_all;\n" ::);
  } else {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
  }
#endif
}

__device__ __forceinline__ void cp_async_fence() {
#if defined(CP_ASYNC_SM80_ENABLED)
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

// load BYTES (and prefetch 128 bytes) from global to shared memory async
template <typename T, int BYTES = 16>
__device__ __forceinline__ void load_smem(T *smem_ptr, T const *gmem_ptr) {
#ifdef CP_ASYNC_SM80_ENABLED
  static_assert(BYTES == 4 || BYTES == 8 || BYTES == 16,
                "cp.async only supports 4, 8, or 16 bytes");

  uint32_t smem_int_ptr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], %2, %3;\n" ::"r"(
                   smem_int_ptr),
               "l"(gmem_ptr),
               "n"(BYTES),
               "r"(BYTES));
#endif
}

template <typename T, int BYTES = 16>
__device__ __forceinline__ void
    load_smem_with_predict(T *smem_ptr, T const *gmem_ptr, bool pred) {
#ifdef CP_ASYNC_SM80_ENABLED
  static_assert(BYTES == 4 || BYTES == 8 || BYTES == 16,
                "cp.async only supports 4, 8, or 16 bytes");
  int src_in_bytes = pred ? BYTES : 0;
  uint32_t smem_int_ptr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], %2, %3;\n" ::"r"(
                   smem_int_ptr),
               "l"(gmem_ptr),
               "n"(BYTES),
               "r"(src_in_bytes));
#endif
}

template <typename T>
__device__ __forceinline__ void ldsm_divergence(uint32_t smem_int_ptr,
                                                uint32_t *R) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
      : "r"(smem_int_ptr));
}

// ldmatrix
template <typename T>
__device__ __forceinline__ void ldsm(T *__restrict__ smem_ptr, uint32_t *R) {
  uint32_t smem_int_ptr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
      : "r"(smem_int_ptr));
}
template <typename T>
__device__ __forceinline__ void ldsm_t(T *__restrict__ smem_ptr, uint32_t *R) {
  uint32_t smem_int_ptr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.trans.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
      : "r"(smem_int_ptr));
}

} // namespace kernel
namespace kernel {
__forceinline__ __device__ float shfl_xor_sync(float x, int lane_mask) {
  float y;
  asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
               : "=f"(y)
               : "f"(x), "r"(lane_mask));
  return y;
}
}
/* Copyright 2025 Mirage Team
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once
namespace kernel {

template <typename T, int BATCH_SIZE, int HIDDEN_DIM>
__device__ __forceinline__ void rms_norm_impl(void const *input_ptr,
                                              void const *weight_ptr,
                                              void *output_ptr,
                                              float eps) {
  static_assert(BATCH_SIZE == 1);
  extern __shared__ char smem[];
  static_assert(HIDDEN_DIM % NUM_THREADS == 0);
  constexpr int ELTS_PER_THREAD = HIDDEN_DIM / NUM_THREADS;
  constexpr int BYTES_PER_THREAD = ELTS_PER_THREAD * sizeof(T);
  constexpr int BYTES_PER_CP = []() {
    if constexpr (BYTES_PER_THREAD % 16 == 0) {
      return 16; // 128bit copy-async
    } else if constexpr (BYTES_PER_THREAD % 8 == 0) {
      return 8; // 64bit copy-async
    } else {
      static_assert(BYTES_PER_THREAD % 4 == 0);
      return 4; // 32bit copy-async
    }
  }();
  constexpr int CHUNK_SIZE = BYTES_PER_CP / sizeof(T);
  constexpr int TILE_SIZE = NUM_THREADS * CHUNK_SIZE;
  static_assert(HIDDEN_DIM % TILE_SIZE == 0);
  constexpr int NUM_TILES = HIDDEN_DIM / TILE_SIZE;
  constexpr int NUM_CHUNKS_OUTPUT = BATCH_SIZE * HIDDEN_DIM / CHUNK_SIZE;

  T const *__restrict__ d_input = static_cast<T const *>(input_ptr);
  T const *__restrict__ d_weight = static_cast<T const *>(weight_ptr);
  T *__restrict__ d_output = static_cast<T *>(output_ptr);

  // using InputDmem =
  //     dmem_row_const<T, BATCH_SIZE, HIDDEN_DIM, HIDDEN_DIM>;
  // using OutputDmem =
  //     dmem_row<T, BATCH_SIZE, HIDDEN_DIM, HIDDEN_DIM>;

  // InputDmem input_dmem(d_input);
  // OutputDmem output_dmem(d_output);

  constexpr size_t SHARED_WEIGHT_BUFFER_OFFSET = sizeof(T) * HIDDEN_DIM;
  constexpr size_t SHARED_OUTPUT_BUFFER_OFFSET =
      SHARED_WEIGHT_BUFFER_OFFSET + sizeof(T) * HIDDEN_DIM;
  constexpr size_t REDUCE_BUFFER_OFFSET =
      SHARED_OUTPUT_BUFFER_OFFSET + sizeof(T) * HIDDEN_DIM;
  T *shared_input_buffer = (T *)(smem);
  T *shared_weight_buffer = (T *)(smem + SHARED_WEIGHT_BUFFER_OFFSET);
  T *shared_output_buffer = (T *)(smem + SHARED_OUTPUT_BUFFER_OFFSET);
  float *reduce_smem = reinterpret_cast<float *>(smem + REDUCE_BUFFER_OFFSET);

  // Warm up input tiles for the first atoms
  {
    load_smem<T, BYTES_PER_CP>(shared_input_buffer + threadIdx.x * CHUNK_SIZE,
                               d_input + threadIdx.x * CHUNK_SIZE);
    load_smem<T, BYTES_PER_CP>(shared_weight_buffer + threadIdx.x * CHUNK_SIZE,
                               d_weight + threadIdx.x * CHUNK_SIZE);
    cp_async_fence();
  }

  float sum = 0.0f;
#pragma unroll
  for (int for_idx = 0; for_idx < NUM_TILES; for_idx++) {
    // copy
    if (for_idx + 1 < NUM_TILES) {
      load_smem<T, BYTES_PER_CP>(
          shared_input_buffer + threadIdx.x * CHUNK_SIZE +
              (for_idx + 1) * TILE_SIZE,
          d_input + threadIdx.x * CHUNK_SIZE + (for_idx + 1) * TILE_SIZE);
      load_smem<T, BYTES_PER_CP>(
          shared_weight_buffer + threadIdx.x * CHUNK_SIZE +
              (for_idx + 1) * TILE_SIZE,
          d_weight + threadIdx.x * CHUNK_SIZE + (for_idx + 1) * TILE_SIZE);
      cp_async_fence();
      cp_async_wait<1>();
    } else if (for_idx + 1 == NUM_TILES) {
      cp_async_wait<0>();
    }
    __syncthreads();
#pragma unroll
    for (int i = threadIdx.x; i < TILE_SIZE; i += NUM_THREADS) {
      float val = (float)shared_input_buffer[for_idx * TILE_SIZE + i];
      sum += val * val;
    }
  }

#pragma unroll
  for (int offset = NUM_THREADS_PER_WARP / 2; offset > 0; offset /= 2) {
    sum += shfl_xor_sync(sum, offset);
  }
  if (threadIdx.x % 32 == 0) {
    reduce_smem[threadIdx.x / 32] = sum;
  }
  __syncthreads();
  sum = threadIdx.x < NUM_WARPS ? reduce_smem[threadIdx.x] : 0.0f;
#pragma unroll
  for (int offset = NUM_WARPS / 2; offset > 0; offset /= 2) {
    sum += shfl_xor_sync(sum, offset);
  }
  if (threadIdx.x == 0) {
    reduce_smem[0] = sum;
  }
  __syncthreads();

  float rms_rcp = rsqrt(reduce_smem[0] / float(HIDDEN_DIM) + eps);

#pragma unroll
  for (int i = threadIdx.x; i < HIDDEN_DIM; i += NUM_THREADS) {
    float val = (float)shared_input_buffer[i];
    float w = (float)shared_weight_buffer[i];
    T normalized = (T)(val * rms_rcp);
    shared_output_buffer[i] = (T)((float)normalized * w);
  }
  __syncthreads();
#pragma unroll
  for (int i = threadIdx.x; i < NUM_CHUNKS_OUTPUT; i += NUM_THREADS) {
    if constexpr (BYTES_PER_CP == 16) {
      *((__uint128_t *)((void *)&d_output[i * CHUNK_SIZE])) =
          *((__uint128_t *)((void *)&shared_output_buffer[i * CHUNK_SIZE]));
    } else if constexpr (BYTES_PER_CP == 8) {
      *((uint64_t *)((void *)&d_output[i * CHUNK_SIZE])) =
          *((uint64_t *)((void *)&shared_output_buffer[i * CHUNK_SIZE]));
    } else { // BYTES_PER_CP == 4
      *((uint32_t *)((void *)&d_output[i * CHUNK_SIZE])) =
          *((uint32_t *)((void *)&shared_output_buffer[i * CHUNK_SIZE]));
    }
  }
}

} // namespace kernel

template<int H>
__global__ void standalone_mirage_norm(__nv_bfloat16 const* x,
                                      __nv_bfloat16 const* w,
                                      __nv_bfloat16* y) {
  kernel::rms_norm_impl<__nv_bfloat16, 1, H>(x + blockIdx.x * H, w,
                                           y + blockIdx.x * H, 1e-6f);
}
extern "C" int launch_mirage_native_ir_norm(void const* x, void const* w,
                                           void* y, int rows, int width,
                                           cudaStream_t stream) {
  if (rows < 1 || rows > 64 || !x || !w || !y) return (int)cudaErrorInvalidValue;
  auto input = static_cast<__nv_bfloat16 const*>(x);
  auto weight = static_cast<__nv_bfloat16 const*>(w);
  auto output = static_cast<__nv_bfloat16*>(y);
  size_t shared = width * 3 * sizeof(__nv_bfloat16) + NUM_WARPS * sizeof(float);
  switch(width) {
    case 256: standalone_mirage_norm<256><<<rows, 128, shared, stream>>>(input, weight, output); break;
    case 512: standalone_mirage_norm<512><<<rows, 128, shared, stream>>>(input, weight, output); break;
    case 1536: standalone_mirage_norm<1536><<<rows, 128, shared, stream>>>(input, weight, output); break;
    case 5376: standalone_mirage_norm<5376><<<rows, 128, shared, stream>>>(input, weight, output); break;
    default: return (int)cudaErrorInvalidValue;
  }
  return (int)cudaGetLastError();
}
