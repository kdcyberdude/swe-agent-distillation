#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_11(bfloat16_t* __restrict__ dtensor10000071_ptr, bfloat16_t const* __restrict__ dtensor10000069_ptr, bfloat16_t const* __restrict__ dtensor10000070_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000191_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000189_ptr = (bfloat16_t*)(buf + 10368);
  bfloat16_t *stensor20000189_ptr = (bfloat16_t*)(buf + 2176);
  bfloat16_t *stensor30000188_ptr = (bfloat16_t*)(buf + 1152);
  bfloat16_t *stensor20000188_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000069 -> stensor 20000188
  const bfloat16_t *dtensor10000069_tile_ptr = dtensor10000069_ptr ;
  using DTensor10000069TileLayout = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000188InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>, DTensor10000069TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000188_async_copy_buf = stensor30000188_ptr;
  // Copy for G->S: dtensor 10000070 -> stensor 20000189
  const bfloat16_t *dtensor10000070_tile_ptr = dtensor10000070_ptr  + blockIdx.x*8*12288;
  using DTensor10000070TileLayout = Layout<Shape<Int<512>, Int<8>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000189InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<512>, Int<8>>, Stride<Int<1>, Int<512>>>{})), DTensor10000070TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000189_async_copy_buf = stensor30000189_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000191 -> dtensor 10000071
  bfloat16_t *dtensor10000071_tile_ptr = dtensor10000071_ptr  + blockIdx.x*8*1;
  using DTensor10000071TileLayout = Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000191OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000071TileLayout, Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<8>>>, NUM_THREADS>;
  
  
  
  using Matmul20000191LayoutA = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000191LayoutB = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<8>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000191LayoutC = Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<8>>>;
  using Matmul20000191LayoutAAligned = Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000191LayoutBAligned = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<16>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000191Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<1>, _1>>, true, false, Matmul20000191LayoutA, Matmul20000191LayoutB, Matmul20000191LayoutC, Matmul20000191LayoutAAligned, Matmul20000191LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000191_accum = Matmul20000191Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000189InputAtom::run(stensor20000189_async_copy_buf, dtensor10000070_tile_ptr, thread_idx);
    STensor20000188InputAtom::run(stensor20000188_async_copy_buf, dtensor10000069_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 24; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 24) {
        STensor20000189InputAtom::run(stensor20000189_ptr, dtensor10000070_tile_ptr + 512*(for_idx+1), thread_idx);
        STensor20000188InputAtom::run(stensor20000188_ptr, dtensor10000069_tile_ptr + 512*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000189_ptr, stensor20000189_async_copy_buf);
      SWAP(stensor20000188_ptr, stensor20000188_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000191Kernel::run(matmul_20000191_accum, stensor20000188_ptr, stensor20000189_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000191Kernel::write_back_mma_rC(stensor20000191_ptr, matmul_20000191_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000191OutputAtom::run(dtensor10000071_tile_ptr, stensor20000191_ptr, thread_idx);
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
    bfloat16_t *dtensor10000071 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000069 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000070 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(192, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 18560;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_11, cudaFuncAttributeMaxDynamicSharedMemorySize, 18560);
    custom_kernel_11<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000071, dtensor10000069, dtensor10000070);
  }
  {
    // OP type: kn_output_op
  }
}

