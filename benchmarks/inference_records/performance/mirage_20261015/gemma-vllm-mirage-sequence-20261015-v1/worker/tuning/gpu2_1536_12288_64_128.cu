#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_19(bfloat16_t* __restrict__ dtensor10000119_ptr, bfloat16_t const* __restrict__ dtensor10000117_ptr, bfloat16_t const* __restrict__ dtensor10000118_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000319_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000317_ptr = (bfloat16_t*)(buf + 17024);
  bfloat16_t *stensor20000317_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor30000316_ptr = (bfloat16_t*)(buf + 384);
  bfloat16_t *stensor20000316_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000117 -> stensor 20000316
  const bfloat16_t *dtensor10000117_tile_ptr = dtensor10000117_ptr ;
  using DTensor10000117TileLayout = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000316InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>, DTensor10000117TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000316_async_copy_buf = stensor30000316_ptr;
  // Copy for G->S: dtensor 10000118 -> stensor 20000317
  const bfloat16_t *dtensor10000118_tile_ptr = dtensor10000118_ptr  + blockIdx.x*64*1536;
  using DTensor10000118TileLayout = Layout<Shape<Int<128>, Int<64>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000317InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<128>, Int<64>>, Stride<Int<1>, Int<128>>>{})), DTensor10000118TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000317_async_copy_buf = stensor30000317_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000319 -> dtensor 10000119
  bfloat16_t *dtensor10000119_tile_ptr = dtensor10000119_ptr  + blockIdx.x*64*1;
  using DTensor10000119TileLayout = Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000319OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000119TileLayout, Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<64>>>, NUM_THREADS>;
  
  
  
  using Matmul20000319LayoutA = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000319LayoutB = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<64>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000319LayoutC = Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<64>>>;
  using Matmul20000319LayoutAAligned = Layout<Shape<Int<128>, Int<16>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000319LayoutBAligned = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<64>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000319Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<4>, _1>>, true, false, Matmul20000319LayoutA, Matmul20000319LayoutB, Matmul20000319LayoutC, Matmul20000319LayoutAAligned, Matmul20000319LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000319_accum = Matmul20000319Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000317InputAtom::run(stensor20000317_async_copy_buf, dtensor10000118_tile_ptr, thread_idx);
    STensor20000316InputAtom::run(stensor20000316_async_copy_buf, dtensor10000117_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 12; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 12) {
        STensor20000317InputAtom::run(stensor20000317_ptr, dtensor10000118_tile_ptr + 128*(for_idx+1), thread_idx);
        STensor20000316InputAtom::run(stensor20000316_ptr, dtensor10000117_tile_ptr + 128*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000317_ptr, stensor20000317_async_copy_buf);
      SWAP(stensor20000316_ptr, stensor20000316_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000319Kernel::run(matmul_20000319_accum, stensor20000316_ptr, stensor20000317_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000319Kernel::write_back_mma_rC(stensor20000319_ptr, matmul_20000319_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000319OutputAtom::run(dtensor10000119_tile_ptr, stensor20000319_ptr, thread_idx);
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
    bfloat16_t *dtensor10000119 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000117 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000118 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(192, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 33408;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_19, cudaFuncAttributeMaxDynamicSharedMemorySize, 33408);
    custom_kernel_19<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000119, dtensor10000117, dtensor10000118);
  }
  {
    // OP type: kn_output_op
  }
}

