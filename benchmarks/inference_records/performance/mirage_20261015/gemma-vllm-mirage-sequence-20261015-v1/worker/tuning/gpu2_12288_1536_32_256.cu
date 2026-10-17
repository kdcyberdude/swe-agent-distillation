#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_28(bfloat16_t* __restrict__ dtensor10000173_ptr, bfloat16_t const* __restrict__ dtensor10000171_ptr, bfloat16_t const* __restrict__ dtensor10000172_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000463_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000461_ptr = (bfloat16_t*)(buf + 17536);
  bfloat16_t *stensor20000461_ptr = (bfloat16_t*)(buf + 1152);
  bfloat16_t *stensor30000460_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor20000460_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000171 -> stensor 20000460
  const bfloat16_t *dtensor10000171_tile_ptr = dtensor10000171_ptr ;
  using DTensor10000171TileLayout = Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000460InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<256>>>, DTensor10000171TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000460_async_copy_buf = stensor30000460_ptr;
  // Copy for G->S: dtensor 10000172 -> stensor 20000461
  const bfloat16_t *dtensor10000172_tile_ptr = dtensor10000172_ptr  + blockIdx.x*32*12288;
  using DTensor10000172TileLayout = Layout<Shape<Int<256>, Int<32>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000461InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<256>, Int<32>>, Stride<Int<1>, Int<256>>>{})), DTensor10000172TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000461_async_copy_buf = stensor30000461_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000463 -> dtensor 10000173
  bfloat16_t *dtensor10000173_tile_ptr = dtensor10000173_ptr  + blockIdx.x*32*1;
  using DTensor10000173TileLayout = Layout<Shape<Int<32>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000463OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000173TileLayout, Layout<Shape<Int<32>, Int<1>>, Stride<Int<1>, Int<32>>>, NUM_THREADS>;
  
  
  
  using Matmul20000463LayoutA = Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<256>>>;
  using Matmul20000463LayoutB = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<32>, Int<256>>, Stride<Int<256>, Int<1>>>{}));
  using Matmul20000463LayoutC = Layout<Shape<Int<32>, Int<1>>, Stride<Int<1>, Int<32>>>;
  using Matmul20000463LayoutAAligned = Layout<Shape<Int<256>, Int<16>>, Stride<Int<1>, Int<256>>>;
  using Matmul20000463LayoutBAligned = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<32>, Int<256>>, Stride<Int<256>, Int<1>>>{}));
  using Matmul20000463Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<4>, _1>>, true, false, Matmul20000463LayoutA, Matmul20000463LayoutB, Matmul20000463LayoutC, Matmul20000463LayoutAAligned, Matmul20000463LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000463_accum = Matmul20000463Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000461InputAtom::run(stensor20000461_async_copy_buf, dtensor10000172_tile_ptr, thread_idx);
    STensor20000460InputAtom::run(stensor20000460_async_copy_buf, dtensor10000171_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 48; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 48) {
        STensor20000461InputAtom::run(stensor20000461_ptr, dtensor10000172_tile_ptr + 256*(for_idx+1), thread_idx);
        STensor20000460InputAtom::run(stensor20000460_ptr, dtensor10000171_tile_ptr + 256*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000461_ptr, stensor20000461_async_copy_buf);
      SWAP(stensor20000460_ptr, stensor20000460_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000463Kernel::run(matmul_20000463_accum, stensor20000460_ptr, stensor20000461_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000463Kernel::write_back_mma_rC(stensor20000463_ptr, matmul_20000463_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000463OutputAtom::run(dtensor10000173_tile_ptr, stensor20000463_ptr, thread_idx);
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
    bfloat16_t *dtensor10000173 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000171 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000172 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(48, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 33920;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_28, cudaFuncAttributeMaxDynamicSharedMemorySize, 33920);
    custom_kernel_28<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000173, dtensor10000171, dtensor10000172);
  }
  {
    // OP type: kn_output_op
  }
}

