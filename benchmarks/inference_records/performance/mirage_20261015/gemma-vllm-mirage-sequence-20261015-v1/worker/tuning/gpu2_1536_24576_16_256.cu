#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_21(bfloat16_t* __restrict__ dtensor10000131_ptr, bfloat16_t const* __restrict__ dtensor10000129_ptr, bfloat16_t const* __restrict__ dtensor10000130_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000351_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000349_ptr = (bfloat16_t*)(buf + 9344);
  bfloat16_t *stensor20000349_ptr = (bfloat16_t*)(buf + 1152);
  bfloat16_t *stensor30000348_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor20000348_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000129 -> stensor 20000348
  const bfloat16_t *dtensor10000129_tile_ptr = dtensor10000129_ptr ;
  using DTensor10000129TileLayout = Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000348InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<256>>>, DTensor10000129TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000348_async_copy_buf = stensor30000348_ptr;
  // Copy for G->S: dtensor 10000130 -> stensor 20000349
  const bfloat16_t *dtensor10000130_tile_ptr = dtensor10000130_ptr  + blockIdx.x*16*1536;
  using DTensor10000130TileLayout = Layout<Shape<Int<256>, Int<16>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000349InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<256>, Int<16>>, Stride<Int<1>, Int<256>>>{})), DTensor10000130TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000349_async_copy_buf = stensor30000349_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000351 -> dtensor 10000131
  bfloat16_t *dtensor10000131_tile_ptr = dtensor10000131_ptr  + blockIdx.x*16*1;
  using DTensor10000131TileLayout = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<24576>>>;
  using STensor20000351OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000131TileLayout, Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<16>>>, NUM_THREADS>;
  
  
  
  using Matmul20000351LayoutA = Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<256>>>;
  using Matmul20000351LayoutB = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<16>, Int<256>>, Stride<Int<256>, Int<1>>>{}));
  using Matmul20000351LayoutC = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<16>>>;
  using Matmul20000351LayoutAAligned = Layout<Shape<Int<256>, Int<16>>, Stride<Int<1>, Int<256>>>;
  using Matmul20000351LayoutBAligned = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<16>, Int<256>>, Stride<Int<256>, Int<1>>>{}));
  using Matmul20000351Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<2>, _1>>, true, false, Matmul20000351LayoutA, Matmul20000351LayoutB, Matmul20000351LayoutC, Matmul20000351LayoutAAligned, Matmul20000351LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000351_accum = Matmul20000351Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000349InputAtom::run(stensor20000349_async_copy_buf, dtensor10000130_tile_ptr, thread_idx);
    STensor20000348InputAtom::run(stensor20000348_async_copy_buf, dtensor10000129_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 6; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 6) {
        STensor20000349InputAtom::run(stensor20000349_ptr, dtensor10000130_tile_ptr + 256*(for_idx+1), thread_idx);
        STensor20000348InputAtom::run(stensor20000348_ptr, dtensor10000129_tile_ptr + 256*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000349_ptr, stensor20000349_async_copy_buf);
      SWAP(stensor20000348_ptr, stensor20000348_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000351Kernel::run(matmul_20000351_accum, stensor20000348_ptr, stensor20000349_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000351Kernel::write_back_mma_rC(stensor20000351_ptr, matmul_20000351_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000351OutputAtom::run(dtensor10000131_tile_ptr, stensor20000351_ptr, thread_idx);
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
    bfloat16_t *dtensor10000131 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000129 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000130 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(1536, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 17536;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_21, cudaFuncAttributeMaxDynamicSharedMemorySize, 17536);
    custom_kernel_21<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000131, dtensor10000129, dtensor10000130);
  }
  {
    // OP type: kn_output_op
  }
}

