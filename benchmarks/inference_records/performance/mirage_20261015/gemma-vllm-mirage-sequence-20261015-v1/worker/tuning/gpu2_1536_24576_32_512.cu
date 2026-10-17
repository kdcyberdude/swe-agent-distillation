#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_24(bfloat16_t* __restrict__ dtensor10000149_ptr, bfloat16_t const* __restrict__ dtensor10000147_ptr, bfloat16_t const* __restrict__ dtensor10000148_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000399_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000397_ptr = (bfloat16_t*)(buf + 34944);
  bfloat16_t *stensor20000397_ptr = (bfloat16_t*)(buf + 2176);
  bfloat16_t *stensor30000396_ptr = (bfloat16_t*)(buf + 1152);
  bfloat16_t *stensor20000396_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000147 -> stensor 20000396
  const bfloat16_t *dtensor10000147_tile_ptr = dtensor10000147_ptr ;
  using DTensor10000147TileLayout = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000396InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>, DTensor10000147TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000396_async_copy_buf = stensor30000396_ptr;
  // Copy for G->S: dtensor 10000148 -> stensor 20000397
  const bfloat16_t *dtensor10000148_tile_ptr = dtensor10000148_ptr  + blockIdx.x*32*1536;
  using DTensor10000148TileLayout = Layout<Shape<Int<512>, Int<32>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000397InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<512>, Int<32>>, Stride<Int<1>, Int<512>>>{})), DTensor10000148TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000397_async_copy_buf = stensor30000397_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000399 -> dtensor 10000149
  bfloat16_t *dtensor10000149_tile_ptr = dtensor10000149_ptr  + blockIdx.x*32*1;
  using DTensor10000149TileLayout = Layout<Shape<Int<32>, Int<1>>, Stride<Int<1>, Int<24576>>>;
  using STensor20000399OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000149TileLayout, Layout<Shape<Int<32>, Int<1>>, Stride<Int<1>, Int<32>>>, NUM_THREADS>;
  
  
  
  using Matmul20000399LayoutA = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000399LayoutB = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<32>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000399LayoutC = Layout<Shape<Int<32>, Int<1>>, Stride<Int<1>, Int<32>>>;
  using Matmul20000399LayoutAAligned = Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000399LayoutBAligned = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<32>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000399Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<4>, _1>>, true, false, Matmul20000399LayoutA, Matmul20000399LayoutB, Matmul20000399LayoutC, Matmul20000399LayoutAAligned, Matmul20000399LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000399_accum = Matmul20000399Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000397InputAtom::run(stensor20000397_async_copy_buf, dtensor10000148_tile_ptr, thread_idx);
    STensor20000396InputAtom::run(stensor20000396_async_copy_buf, dtensor10000147_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 3; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 3) {
        STensor20000397InputAtom::run(stensor20000397_ptr, dtensor10000148_tile_ptr + 512*(for_idx+1), thread_idx);
        STensor20000396InputAtom::run(stensor20000396_ptr, dtensor10000147_tile_ptr + 512*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000397_ptr, stensor20000397_async_copy_buf);
      SWAP(stensor20000396_ptr, stensor20000396_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000399Kernel::run(matmul_20000399_accum, stensor20000396_ptr, stensor20000397_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000399Kernel::write_back_mma_rC(stensor20000399_ptr, matmul_20000399_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000399OutputAtom::run(dtensor10000149_tile_ptr, stensor20000399_ptr, thread_idx);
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
    bfloat16_t *dtensor10000149 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000147 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000148 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(768, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 67712;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_24, cudaFuncAttributeMaxDynamicSharedMemorySize, 67712);
    custom_kernel_24<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000149, dtensor10000147, dtensor10000148);
  }
  {
    // OP type: kn_output_op
  }
}

