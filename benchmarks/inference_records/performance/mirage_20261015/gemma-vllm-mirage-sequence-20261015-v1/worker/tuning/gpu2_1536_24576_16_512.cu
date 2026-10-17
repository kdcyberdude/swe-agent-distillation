#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_22(bfloat16_t* __restrict__ dtensor10000137_ptr, bfloat16_t const* __restrict__ dtensor10000135_ptr, bfloat16_t const* __restrict__ dtensor10000136_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000367_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000365_ptr = (bfloat16_t*)(buf + 18560);
  bfloat16_t *stensor20000365_ptr = (bfloat16_t*)(buf + 2176);
  bfloat16_t *stensor30000364_ptr = (bfloat16_t*)(buf + 1152);
  bfloat16_t *stensor20000364_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000135 -> stensor 20000364
  const bfloat16_t *dtensor10000135_tile_ptr = dtensor10000135_ptr ;
  using DTensor10000135TileLayout = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000364InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>, DTensor10000135TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000364_async_copy_buf = stensor30000364_ptr;
  // Copy for G->S: dtensor 10000136 -> stensor 20000365
  const bfloat16_t *dtensor10000136_tile_ptr = dtensor10000136_ptr  + blockIdx.x*16*1536;
  using DTensor10000136TileLayout = Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000365InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<512>>>{})), DTensor10000136TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000365_async_copy_buf = stensor30000365_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000367 -> dtensor 10000137
  bfloat16_t *dtensor10000137_tile_ptr = dtensor10000137_ptr  + blockIdx.x*16*1;
  using DTensor10000137TileLayout = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<1>>>;
  using STensor20000367OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000137TileLayout, Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<1>>>, NUM_THREADS>;
  
  
  
  using Matmul20000367LayoutA = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000367LayoutB = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<16>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000367LayoutC = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<1>>>;
  using Matmul20000367LayoutAAligned = Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000367LayoutBAligned = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<16>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000367Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<2>, _1>>, true, false, Matmul20000367LayoutA, Matmul20000367LayoutB, Matmul20000367LayoutC, Matmul20000367LayoutAAligned, Matmul20000367LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000367_accum = Matmul20000367Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000365InputAtom::run(stensor20000365_async_copy_buf, dtensor10000136_tile_ptr, thread_idx);
    STensor20000364InputAtom::run(stensor20000364_async_copy_buf, dtensor10000135_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 3; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 3) {
        STensor20000365InputAtom::run(stensor20000365_ptr, dtensor10000136_tile_ptr + 512*(for_idx+1), thread_idx);
        STensor20000364InputAtom::run(stensor20000364_ptr, dtensor10000135_tile_ptr + 512*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000365_ptr, stensor20000365_async_copy_buf);
      SWAP(stensor20000364_ptr, stensor20000364_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000367Kernel::run(matmul_20000367_accum, stensor20000364_ptr, stensor20000365_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000367Kernel::write_back_mma_rC(stensor20000367_ptr, matmul_20000367_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000367OutputAtom::run(dtensor10000137_tile_ptr, stensor20000367_ptr, thread_idx);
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
    bfloat16_t *dtensor10000137 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000135 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000136 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(1536, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 34944;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_22, cudaFuncAttributeMaxDynamicSharedMemorySize, 34944);
    custom_kernel_22<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000137, dtensor10000135, dtensor10000136);
  }
  {
    // OP type: kn_output_op
  }
}

