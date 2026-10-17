#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_8(bfloat16_t* __restrict__ dtensor10000053_ptr, bfloat16_t const* __restrict__ dtensor10000051_ptr, bfloat16_t const* __restrict__ dtensor10000052_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000143_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000141_ptr = (bfloat16_t*)(buf + 18560);
  bfloat16_t *stensor20000141_ptr = (bfloat16_t*)(buf + 2176);
  bfloat16_t *stensor30000140_ptr = (bfloat16_t*)(buf + 1152);
  bfloat16_t *stensor20000140_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000051 -> stensor 20000140
  const bfloat16_t *dtensor10000051_tile_ptr = dtensor10000051_ptr ;
  using DTensor10000051TileLayout = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000140InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>, DTensor10000051TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000140_async_copy_buf = stensor30000140_ptr;
  // Copy for G->S: dtensor 10000052 -> stensor 20000141
  const bfloat16_t *dtensor10000052_tile_ptr = dtensor10000052_ptr  + blockIdx.x*16*12288;
  using DTensor10000052TileLayout = Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000141InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<512>>>{})), DTensor10000052TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000141_async_copy_buf = stensor30000141_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000143 -> dtensor 10000053
  bfloat16_t *dtensor10000053_tile_ptr = dtensor10000053_ptr  + blockIdx.x*16*1;
  using DTensor10000053TileLayout = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<1>>>;
  using STensor20000143OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000053TileLayout, Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<1>>>, NUM_THREADS>;
  
  
  
  using Matmul20000143LayoutA = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000143LayoutB = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<16>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000143LayoutC = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<1>>>;
  using Matmul20000143LayoutAAligned = Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000143LayoutBAligned = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<16>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000143Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<2>, _1>>, true, false, Matmul20000143LayoutA, Matmul20000143LayoutB, Matmul20000143LayoutC, Matmul20000143LayoutAAligned, Matmul20000143LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000143_accum = Matmul20000143Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000141InputAtom::run(stensor20000141_async_copy_buf, dtensor10000052_tile_ptr, thread_idx);
    STensor20000140InputAtom::run(stensor20000140_async_copy_buf, dtensor10000051_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 24; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 24) {
        STensor20000141InputAtom::run(stensor20000141_ptr, dtensor10000052_tile_ptr + 512*(for_idx+1), thread_idx);
        STensor20000140InputAtom::run(stensor20000140_ptr, dtensor10000051_tile_ptr + 512*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000141_ptr, stensor20000141_async_copy_buf);
      SWAP(stensor20000140_ptr, stensor20000140_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000143Kernel::run(matmul_20000143_accum, stensor20000140_ptr, stensor20000141_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000143Kernel::write_back_mma_rC(stensor20000143_ptr, matmul_20000143_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000143OutputAtom::run(dtensor10000053_tile_ptr, stensor20000143_ptr, thread_idx);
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
    bfloat16_t *dtensor10000053 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000051 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000052 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(96, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 34944;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_8, cudaFuncAttributeMaxDynamicSharedMemorySize, 34944);
    custom_kernel_8<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000053, dtensor10000051, dtensor10000052);
  }
  {
    // OP type: kn_output_op
  }
}

