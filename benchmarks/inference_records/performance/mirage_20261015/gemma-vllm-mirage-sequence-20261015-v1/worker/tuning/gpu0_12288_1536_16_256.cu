#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_7(bfloat16_t* __restrict__ dtensor10000047_ptr, bfloat16_t const* __restrict__ dtensor10000045_ptr, bfloat16_t const* __restrict__ dtensor10000046_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000127_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000125_ptr = (bfloat16_t*)(buf + 9344);
  bfloat16_t *stensor20000125_ptr = (bfloat16_t*)(buf + 1152);
  bfloat16_t *stensor30000124_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor20000124_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000045 -> stensor 20000124
  const bfloat16_t *dtensor10000045_tile_ptr = dtensor10000045_ptr ;
  using DTensor10000045TileLayout = Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000124InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<256>>>, DTensor10000045TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000124_async_copy_buf = stensor30000124_ptr;
  // Copy for G->S: dtensor 10000046 -> stensor 20000125
  const bfloat16_t *dtensor10000046_tile_ptr = dtensor10000046_ptr  + blockIdx.x*16*12288;
  using DTensor10000046TileLayout = Layout<Shape<Int<256>, Int<16>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000125InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<256>, Int<16>>, Stride<Int<1>, Int<256>>>{})), DTensor10000046TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000125_async_copy_buf = stensor30000125_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000127 -> dtensor 10000047
  bfloat16_t *dtensor10000047_tile_ptr = dtensor10000047_ptr  + blockIdx.x*16*1;
  using DTensor10000047TileLayout = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000127OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000047TileLayout, Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<16>>>, NUM_THREADS>;
  
  
  
  using Matmul20000127LayoutA = Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<256>>>;
  using Matmul20000127LayoutB = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<16>, Int<256>>, Stride<Int<256>, Int<1>>>{}));
  using Matmul20000127LayoutC = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<16>>>;
  using Matmul20000127LayoutAAligned = Layout<Shape<Int<256>, Int<16>>, Stride<Int<1>, Int<256>>>;
  using Matmul20000127LayoutBAligned = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<16>, Int<256>>, Stride<Int<256>, Int<1>>>{}));
  using Matmul20000127Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<2>, _1>>, true, false, Matmul20000127LayoutA, Matmul20000127LayoutB, Matmul20000127LayoutC, Matmul20000127LayoutAAligned, Matmul20000127LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000127_accum = Matmul20000127Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000125InputAtom::run(stensor20000125_async_copy_buf, dtensor10000046_tile_ptr, thread_idx);
    STensor20000124InputAtom::run(stensor20000124_async_copy_buf, dtensor10000045_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 48; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 48) {
        STensor20000125InputAtom::run(stensor20000125_ptr, dtensor10000046_tile_ptr + 256*(for_idx+1), thread_idx);
        STensor20000124InputAtom::run(stensor20000124_ptr, dtensor10000045_tile_ptr + 256*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000125_ptr, stensor20000125_async_copy_buf);
      SWAP(stensor20000124_ptr, stensor20000124_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000127Kernel::run(matmul_20000127_accum, stensor20000124_ptr, stensor20000125_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000127Kernel::write_back_mma_rC(stensor20000127_ptr, matmul_20000127_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000127OutputAtom::run(dtensor10000047_tile_ptr, stensor20000127_ptr, thread_idx);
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
    bfloat16_t *dtensor10000047 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000045 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000046 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(96, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 17536;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_7, cudaFuncAttributeMaxDynamicSharedMemorySize, 17536);
    custom_kernel_7<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000047, dtensor10000045, dtensor10000046);
  }
  {
    // OP type: kn_output_op
  }
}

