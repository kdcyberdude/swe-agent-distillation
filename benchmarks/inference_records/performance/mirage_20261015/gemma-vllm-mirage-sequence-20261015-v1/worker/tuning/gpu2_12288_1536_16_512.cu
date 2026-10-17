#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_27(bfloat16_t* __restrict__ dtensor10000167_ptr, bfloat16_t const* __restrict__ dtensor10000165_ptr, bfloat16_t const* __restrict__ dtensor10000166_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000447_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000445_ptr = (bfloat16_t*)(buf + 18560);
  bfloat16_t *stensor20000445_ptr = (bfloat16_t*)(buf + 2176);
  bfloat16_t *stensor30000444_ptr = (bfloat16_t*)(buf + 1152);
  bfloat16_t *stensor20000444_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000165 -> stensor 20000444
  const bfloat16_t *dtensor10000165_tile_ptr = dtensor10000165_ptr ;
  using DTensor10000165TileLayout = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000444InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>, DTensor10000165TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000444_async_copy_buf = stensor30000444_ptr;
  // Copy for G->S: dtensor 10000166 -> stensor 20000445
  const bfloat16_t *dtensor10000166_tile_ptr = dtensor10000166_ptr  + blockIdx.x*16*12288;
  using DTensor10000166TileLayout = Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000445InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<512>>>{})), DTensor10000166TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000445_async_copy_buf = stensor30000445_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000447 -> dtensor 10000167
  bfloat16_t *dtensor10000167_tile_ptr = dtensor10000167_ptr  + blockIdx.x*16*1;
  using DTensor10000167TileLayout = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000447OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000167TileLayout, Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<16>>>, NUM_THREADS>;
  
  
  
  using Matmul20000447LayoutA = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000447LayoutB = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<16>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000447LayoutC = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<16>>>;
  using Matmul20000447LayoutAAligned = Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000447LayoutBAligned = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<16>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000447Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<2>, _1>>, true, false, Matmul20000447LayoutA, Matmul20000447LayoutB, Matmul20000447LayoutC, Matmul20000447LayoutAAligned, Matmul20000447LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000447_accum = Matmul20000447Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000445InputAtom::run(stensor20000445_async_copy_buf, dtensor10000166_tile_ptr, thread_idx);
    STensor20000444InputAtom::run(stensor20000444_async_copy_buf, dtensor10000165_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 24; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 24) {
        STensor20000445InputAtom::run(stensor20000445_ptr, dtensor10000166_tile_ptr + 512*(for_idx+1), thread_idx);
        STensor20000444InputAtom::run(stensor20000444_ptr, dtensor10000165_tile_ptr + 512*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000445_ptr, stensor20000445_async_copy_buf);
      SWAP(stensor20000444_ptr, stensor20000444_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000447Kernel::run(matmul_20000447_accum, stensor20000444_ptr, stensor20000445_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000447Kernel::write_back_mma_rC(stensor20000447_ptr, matmul_20000447_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000447OutputAtom::run(dtensor10000167_tile_ptr, stensor20000447_ptr, thread_idx);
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
    bfloat16_t *dtensor10000167 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000165 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000166 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(96, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 34944;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_27, cudaFuncAttributeMaxDynamicSharedMemorySize, 34944);
    custom_kernel_27<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000167, dtensor10000165, dtensor10000166);
  }
  {
    // OP type: kn_output_op
  }
}

