#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_32(bfloat16_t* __restrict__ dtensor10000197_ptr, bfloat16_t const* __restrict__ dtensor10000195_ptr, bfloat16_t const* __restrict__ dtensor10000196_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000527_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000525_ptr = (bfloat16_t*)(buf + 17024);
  bfloat16_t *stensor20000525_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor30000524_ptr = (bfloat16_t*)(buf + 384);
  bfloat16_t *stensor20000524_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000195 -> stensor 20000524
  const bfloat16_t *dtensor10000195_tile_ptr = dtensor10000195_ptr ;
  using DTensor10000195TileLayout = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000524InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>, DTensor10000195TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000524_async_copy_buf = stensor30000524_ptr;
  // Copy for G->S: dtensor 10000196 -> stensor 20000525
  const bfloat16_t *dtensor10000196_tile_ptr = dtensor10000196_ptr  + blockIdx.x*64*1536;
  using DTensor10000196TileLayout = Layout<Shape<Int<128>, Int<64>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000525InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<128>, Int<64>>, Stride<Int<1>, Int<128>>>{})), DTensor10000196TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000525_async_copy_buf = stensor30000525_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000527 -> dtensor 10000197
  bfloat16_t *dtensor10000197_tile_ptr = dtensor10000197_ptr  + blockIdx.x*64*1;
  using DTensor10000197TileLayout = Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<65536>>>;
  using STensor20000527OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000197TileLayout, Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<64>>>, NUM_THREADS>;
  
  
  
  using Matmul20000527LayoutA = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000527LayoutB = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<64>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000527LayoutC = Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<64>>>;
  using Matmul20000527LayoutAAligned = Layout<Shape<Int<128>, Int<16>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000527LayoutBAligned = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<64>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000527Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<4>, _1>>, true, false, Matmul20000527LayoutA, Matmul20000527LayoutB, Matmul20000527LayoutC, Matmul20000527LayoutAAligned, Matmul20000527LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000527_accum = Matmul20000527Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000525InputAtom::run(stensor20000525_async_copy_buf, dtensor10000196_tile_ptr, thread_idx);
    STensor20000524InputAtom::run(stensor20000524_async_copy_buf, dtensor10000195_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 12; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 12) {
        STensor20000525InputAtom::run(stensor20000525_ptr, dtensor10000196_tile_ptr + 128*(for_idx+1), thread_idx);
        STensor20000524InputAtom::run(stensor20000524_ptr, dtensor10000195_tile_ptr + 128*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000525_ptr, stensor20000525_async_copy_buf);
      SWAP(stensor20000524_ptr, stensor20000524_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000527Kernel::run(matmul_20000527_accum, stensor20000524_ptr, stensor20000525_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000527Kernel::write_back_mma_rC(stensor20000527_ptr, matmul_20000527_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000527OutputAtom::run(dtensor10000197_tile_ptr, stensor20000527_ptr, thread_idx);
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
    bfloat16_t *dtensor10000197 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000195 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000196 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(1024, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 33408;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_32, cudaFuncAttributeMaxDynamicSharedMemorySize, 33408);
    custom_kernel_32<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000197, dtensor10000195, dtensor10000196);
  }
  {
    // OP type: kn_output_op
  }
}

