#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

static __device__ unsigned long long mirage_hits=0;
__global__ void __launch_bounds__(128) custom_kernel_9(bfloat16_t* __restrict__ dtensor10000059_ptr, bfloat16_t const* __restrict__ dtensor10000057_ptr, bfloat16_t const* __restrict__ dtensor10000058_ptr, bfloat16_t* __restrict__ mirage_last_input) {
  if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0) {
    if (threadIdx.x==0) atomicAdd(&mirage_hits, 1ULL);
    if (mirage_last_input) for (int i=threadIdx.x;i<10240;i+=blockDim.x) mirage_last_input[i]=dtensor10000057_ptr[i];
  }

  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000159_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000157_ptr = (bfloat16_t*)(buf + 17024);
  bfloat16_t *stensor20000157_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor30000156_ptr = (bfloat16_t*)(buf + 384);
  bfloat16_t *stensor20000156_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000057 -> stensor 20000156
  const bfloat16_t *dtensor10000057_tile_ptr = dtensor10000057_ptr ;
  using DTensor10000057TileLayout = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<10240>>>;
  using STensor20000156InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>, DTensor10000057TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000156_async_copy_buf = stensor30000156_ptr;
  // Copy for G->S: dtensor 10000058 -> stensor 20000157
  const bfloat16_t *dtensor10000058_tile_ptr = dtensor10000058_ptr  + blockIdx.x*64*10240;
  using DTensor10000058TileLayout = Layout<Shape<Int<128>, Int<64>>, Stride<Int<1>, Int<10240>>>;
  using STensor20000157InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<128>, Int<64>>, Stride<Int<1>, Int<128>>>{})), DTensor10000058TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000157_async_copy_buf = stensor30000157_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000159 -> dtensor 10000059
  bfloat16_t *dtensor10000059_tile_ptr = dtensor10000059_ptr  + blockIdx.x*64*1;
  using DTensor10000059TileLayout = Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<5120>>>;
  using STensor20000159OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000059TileLayout, Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<64>>>, NUM_THREADS>;
  
  
  
  using Matmul20000159LayoutA = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000159LayoutB = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<64>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000159LayoutC = Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<64>>>;
  using Matmul20000159LayoutAAligned = Layout<Shape<Int<128>, Int<16>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000159LayoutBAligned = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<64>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000159Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<4>, _1>>, true, false, Matmul20000159LayoutA, Matmul20000159LayoutB, Matmul20000159LayoutC, Matmul20000159LayoutAAligned, Matmul20000159LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000159_accum = Matmul20000159Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000157InputAtom::run(stensor20000157_async_copy_buf, dtensor10000058_tile_ptr, thread_idx);
    STensor20000156InputAtom::run(stensor20000156_async_copy_buf, dtensor10000057_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 80; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 80) {
        STensor20000157InputAtom::run(stensor20000157_ptr, dtensor10000058_tile_ptr + 128*(for_idx+1), thread_idx);
        STensor20000156InputAtom::run(stensor20000156_ptr, dtensor10000057_tile_ptr + 128*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000157_ptr, stensor20000157_async_copy_buf);
      SWAP(stensor20000156_ptr, stensor20000156_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000159Kernel::run(matmul_20000159_accum, stensor20000156_ptr, stensor20000157_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000159Kernel::write_back_mma_rC(stensor20000159_ptr, matmul_20000159_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000159OutputAtom::run(dtensor10000059_tile_ptr, stensor20000159_ptr, thread_idx);
  }
}


static void _init() {
}


static void _execute_mugraph(std::vector<void const *> input_tensors, std::vector<void*> output_tensors, void* buf, cudaStream_t stream, void * profiler_buffer){
  {
    // OP type: kn_input_op
  }
  {
    // OP type: kn_input_op
  }
  {
    // OP type: kn_customized_op
    bfloat16_t *dtensor10000059 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000057 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000058 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(80, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 33408;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_9, cudaFuncAttributeMaxDynamicSharedMemorySize, 33408);
    custom_kernel_9<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000059, dtensor10000057, dtensor10000058, (bfloat16_t*)buf);
  }
  {
    // OP type: kn_output_op
  }
}



extern "C" __attribute__((visibility("default")))
int mirage_launch(void const* x, void const* weight, void* y, void* last_input, cudaStream_t stream) {
  execute_mugraph({x,weight},{y},last_input,stream,nullptr);
  return static_cast<int>(cudaGetLastError());
}

extern "C" __attribute__((visibility("default")))
int mirage_read_hits(unsigned long long* out, cudaStream_t stream) {
  cudaError_t result=cudaMemcpyFromSymbolAsync(out,mirage_hits,sizeof(*out),0,cudaMemcpyDeviceToHost,stream);
  if (result!=cudaSuccess) return static_cast<int>(result);
  return static_cast<int>(cudaStreamSynchronize(stream));
}
