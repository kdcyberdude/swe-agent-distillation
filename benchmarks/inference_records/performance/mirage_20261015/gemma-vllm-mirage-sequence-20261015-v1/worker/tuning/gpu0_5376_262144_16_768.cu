#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_18(bfloat16_t* __restrict__ dtensor10000113_ptr, bfloat16_t const* __restrict__ dtensor10000111_ptr, bfloat16_t const* __restrict__ dtensor10000112_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000303_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000301_ptr = (bfloat16_t*)(buf + 28032);
  bfloat16_t *stensor20000301_ptr = (bfloat16_t*)(buf + 3200);
  bfloat16_t *stensor30000300_ptr = (bfloat16_t*)(buf + 1664);
  bfloat16_t *stensor20000300_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000111 -> stensor 20000300
  const bfloat16_t *dtensor10000111_tile_ptr = dtensor10000111_ptr ;
  using DTensor10000111TileLayout = Layout<Shape<Int<768>, Int<1>>, Stride<Int<1>, Int<5376>>>;
  using STensor20000300InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<768>, Int<1>>, Stride<Int<1>, Int<768>>>, DTensor10000111TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000300_async_copy_buf = stensor30000300_ptr;
  // Copy for G->S: dtensor 10000112 -> stensor 20000301
  const bfloat16_t *dtensor10000112_tile_ptr = dtensor10000112_ptr  + blockIdx.x*16*5376;
  using DTensor10000112TileLayout = Layout<Shape<Int<768>, Int<16>>, Stride<Int<1>, Int<5376>>>;
  using STensor20000301InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<768>, Int<16>>, Stride<Int<1>, Int<776>>>, DTensor10000112TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000301_async_copy_buf = stensor30000301_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000303 -> dtensor 10000113
  bfloat16_t *dtensor10000113_tile_ptr = dtensor10000113_ptr  + blockIdx.x*16*1;
  using DTensor10000113TileLayout = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<65536>>>;
  using STensor20000303OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000113TileLayout, Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<16>>>, NUM_THREADS>;
  
  
  
  using Matmul20000303LayoutA = Layout<Shape<Int<768>, Int<1>>, Stride<Int<1>, Int<768>>>;
  using Matmul20000303LayoutB = Layout<Shape<Int<16>, Int<768>>, Stride<Int<776>, Int<1>>>;
  using Matmul20000303LayoutC = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<16>>>;
  using Matmul20000303LayoutAAligned = Layout<Shape<Int<768>, Int<16>>, Stride<Int<1>, Int<768>>>;
  using Matmul20000303LayoutBAligned = Layout<Shape<Int<16>, Int<768>>, Stride<Int<768>, Int<1>>>;
  using Matmul20000303Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<2>, _1>>, true, false, Matmul20000303LayoutA, Matmul20000303LayoutB, Matmul20000303LayoutC, Matmul20000303LayoutAAligned, Matmul20000303LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000303_accum = Matmul20000303Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000301InputAtom::run(stensor20000301_async_copy_buf, dtensor10000112_tile_ptr, thread_idx);
    STensor20000300InputAtom::run(stensor20000300_async_copy_buf, dtensor10000111_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 7; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 7) {
        STensor20000301InputAtom::run(stensor20000301_ptr, dtensor10000112_tile_ptr + 768*(for_idx+1), thread_idx);
        STensor20000300InputAtom::run(stensor20000300_ptr, dtensor10000111_tile_ptr + 768*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000301_ptr, stensor20000301_async_copy_buf);
      SWAP(stensor20000300_ptr, stensor20000300_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000303Kernel::run(matmul_20000303_accum, stensor20000300_ptr, stensor20000301_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000303Kernel::write_back_mma_rC(stensor20000303_ptr, matmul_20000303_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000303OutputAtom::run(dtensor10000113_tile_ptr, stensor20000303_ptr, thread_idx);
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
    bfloat16_t *dtensor10000113 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000111 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000112 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(4096, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 52864;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_18, cudaFuncAttributeMaxDynamicSharedMemorySize, 52864);
    custom_kernel_18<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000113, dtensor10000111, dtensor10000112);
  }
  {
    // OP type: kn_output_op
  }
}

