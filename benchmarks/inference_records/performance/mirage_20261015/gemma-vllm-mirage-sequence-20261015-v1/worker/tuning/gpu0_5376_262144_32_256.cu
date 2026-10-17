#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_17(bfloat16_t* __restrict__ dtensor10000107_ptr, bfloat16_t const* __restrict__ dtensor10000105_ptr, bfloat16_t const* __restrict__ dtensor10000106_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000287_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000285_ptr = (bfloat16_t*)(buf + 17536);
  bfloat16_t *stensor20000285_ptr = (bfloat16_t*)(buf + 1152);
  bfloat16_t *stensor30000284_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor20000284_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000105 -> stensor 20000284
  const bfloat16_t *dtensor10000105_tile_ptr = dtensor10000105_ptr ;
  using DTensor10000105TileLayout = Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<5376>>>;
  using STensor20000284InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<256>>>, DTensor10000105TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000284_async_copy_buf = stensor30000284_ptr;
  // Copy for G->S: dtensor 10000106 -> stensor 20000285
  const bfloat16_t *dtensor10000106_tile_ptr = dtensor10000106_ptr  + blockIdx.x*32*5376;
  using DTensor10000106TileLayout = Layout<Shape<Int<256>, Int<32>>, Stride<Int<1>, Int<5376>>>;
  using STensor20000285InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<256>, Int<32>>, Stride<Int<1>, Int<256>>>{})), DTensor10000106TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000285_async_copy_buf = stensor30000285_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000287 -> dtensor 10000107
  bfloat16_t *dtensor10000107_tile_ptr = dtensor10000107_ptr  + blockIdx.x*32*1;
  using DTensor10000107TileLayout = Layout<Shape<Int<32>, Int<1>>, Stride<Int<1>, Int<65536>>>;
  using STensor20000287OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000107TileLayout, Layout<Shape<Int<32>, Int<1>>, Stride<Int<1>, Int<32>>>, NUM_THREADS>;
  
  
  
  using Matmul20000287LayoutA = Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<256>>>;
  using Matmul20000287LayoutB = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<32>, Int<256>>, Stride<Int<256>, Int<1>>>{}));
  using Matmul20000287LayoutC = Layout<Shape<Int<32>, Int<1>>, Stride<Int<1>, Int<32>>>;
  using Matmul20000287LayoutAAligned = Layout<Shape<Int<256>, Int<16>>, Stride<Int<1>, Int<256>>>;
  using Matmul20000287LayoutBAligned = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<32>, Int<256>>, Stride<Int<256>, Int<1>>>{}));
  using Matmul20000287Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<4>, _1>>, true, false, Matmul20000287LayoutA, Matmul20000287LayoutB, Matmul20000287LayoutC, Matmul20000287LayoutAAligned, Matmul20000287LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000287_accum = Matmul20000287Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000285InputAtom::run(stensor20000285_async_copy_buf, dtensor10000106_tile_ptr, thread_idx);
    STensor20000284InputAtom::run(stensor20000284_async_copy_buf, dtensor10000105_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 21; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 21) {
        STensor20000285InputAtom::run(stensor20000285_ptr, dtensor10000106_tile_ptr + 256*(for_idx+1), thread_idx);
        STensor20000284InputAtom::run(stensor20000284_ptr, dtensor10000105_tile_ptr + 256*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000285_ptr, stensor20000285_async_copy_buf);
      SWAP(stensor20000284_ptr, stensor20000284_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000287Kernel::run(matmul_20000287_accum, stensor20000284_ptr, stensor20000285_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000287Kernel::write_back_mma_rC(stensor20000287_ptr, matmul_20000287_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000287OutputAtom::run(dtensor10000107_tile_ptr, stensor20000287_ptr, thread_idx);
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
    bfloat16_t *dtensor10000107 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000105 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000106 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(2048, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 33920;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_17, cudaFuncAttributeMaxDynamicSharedMemorySize, 33920);
    custom_kernel_17<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000107, dtensor10000105, dtensor10000106);
  }
  {
    // OP type: kn_output_op
  }
}

