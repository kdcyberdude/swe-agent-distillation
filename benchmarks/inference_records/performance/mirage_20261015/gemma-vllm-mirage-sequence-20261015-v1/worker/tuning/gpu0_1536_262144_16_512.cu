#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_15(bfloat16_t* __restrict__ dtensor10000095_ptr, bfloat16_t const* __restrict__ dtensor10000093_ptr, bfloat16_t const* __restrict__ dtensor10000094_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000255_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000253_ptr = (bfloat16_t*)(buf + 18560);
  bfloat16_t *stensor20000253_ptr = (bfloat16_t*)(buf + 2176);
  bfloat16_t *stensor30000252_ptr = (bfloat16_t*)(buf + 1152);
  bfloat16_t *stensor20000252_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000093 -> stensor 20000252
  const bfloat16_t *dtensor10000093_tile_ptr = dtensor10000093_ptr ;
  using DTensor10000093TileLayout = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000252InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>, DTensor10000093TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000252_async_copy_buf = stensor30000252_ptr;
  // Copy for G->S: dtensor 10000094 -> stensor 20000253
  const bfloat16_t *dtensor10000094_tile_ptr = dtensor10000094_ptr  + blockIdx.x*16*1536;
  using DTensor10000094TileLayout = Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000253InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<512>>>{})), DTensor10000094TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000253_async_copy_buf = stensor30000253_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000255 -> dtensor 10000095
  bfloat16_t *dtensor10000095_tile_ptr = dtensor10000095_ptr  + blockIdx.x*16*1;
  using DTensor10000095TileLayout = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<65536>>>;
  using STensor20000255OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000095TileLayout, Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<16>>>, NUM_THREADS>;
  
  
  
  using Matmul20000255LayoutA = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000255LayoutB = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<16>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000255LayoutC = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<16>>>;
  using Matmul20000255LayoutAAligned = Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000255LayoutBAligned = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<16>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000255Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<2>, _1>>, true, false, Matmul20000255LayoutA, Matmul20000255LayoutB, Matmul20000255LayoutC, Matmul20000255LayoutAAligned, Matmul20000255LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000255_accum = Matmul20000255Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000253InputAtom::run(stensor20000253_async_copy_buf, dtensor10000094_tile_ptr, thread_idx);
    STensor20000252InputAtom::run(stensor20000252_async_copy_buf, dtensor10000093_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 3; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 3) {
        STensor20000253InputAtom::run(stensor20000253_ptr, dtensor10000094_tile_ptr + 512*(for_idx+1), thread_idx);
        STensor20000252InputAtom::run(stensor20000252_ptr, dtensor10000093_tile_ptr + 512*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000253_ptr, stensor20000253_async_copy_buf);
      SWAP(stensor20000252_ptr, stensor20000252_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000255Kernel::run(matmul_20000255_accum, stensor20000252_ptr, stensor20000253_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000255Kernel::write_back_mma_rC(stensor20000255_ptr, matmul_20000255_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000255OutputAtom::run(dtensor10000095_tile_ptr, stensor20000255_ptr, thread_idx);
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
    bfloat16_t *dtensor10000095 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000093 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000094 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(4096, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 34944;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_15, cudaFuncAttributeMaxDynamicSharedMemorySize, 34944);
    custom_kernel_15<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000095, dtensor10000093, dtensor10000094);
  }
  {
    // OP type: kn_output_op
  }
}

