#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_30(bfloat16_t* __restrict__ dtensor10000185_ptr, bfloat16_t const* __restrict__ dtensor10000183_ptr, bfloat16_t const* __restrict__ dtensor10000184_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000495_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000493_ptr = (bfloat16_t*)(buf + 10368);
  bfloat16_t *stensor20000493_ptr = (bfloat16_t*)(buf + 2176);
  bfloat16_t *stensor30000492_ptr = (bfloat16_t*)(buf + 1152);
  bfloat16_t *stensor20000492_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000183 -> stensor 20000492
  const bfloat16_t *dtensor10000183_tile_ptr = dtensor10000183_ptr ;
  using DTensor10000183TileLayout = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000492InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>, DTensor10000183TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000492_async_copy_buf = stensor30000492_ptr;
  // Copy for G->S: dtensor 10000184 -> stensor 20000493
  const bfloat16_t *dtensor10000184_tile_ptr = dtensor10000184_ptr  + blockIdx.x*8*12288;
  using DTensor10000184TileLayout = Layout<Shape<Int<512>, Int<8>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000493InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<512>, Int<8>>, Stride<Int<1>, Int<512>>>{})), DTensor10000184TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000493_async_copy_buf = stensor30000493_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000495 -> dtensor 10000185
  bfloat16_t *dtensor10000185_tile_ptr = dtensor10000185_ptr  + blockIdx.x*8*1;
  using DTensor10000185TileLayout = Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000495OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000185TileLayout, Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<8>>>, NUM_THREADS>;
  
  
  
  using Matmul20000495LayoutA = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000495LayoutB = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<8>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000495LayoutC = Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<8>>>;
  using Matmul20000495LayoutAAligned = Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000495LayoutBAligned = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<16>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000495Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<1>, _1>>, true, false, Matmul20000495LayoutA, Matmul20000495LayoutB, Matmul20000495LayoutC, Matmul20000495LayoutAAligned, Matmul20000495LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000495_accum = Matmul20000495Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000493InputAtom::run(stensor20000493_async_copy_buf, dtensor10000184_tile_ptr, thread_idx);
    STensor20000492InputAtom::run(stensor20000492_async_copy_buf, dtensor10000183_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 24; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 24) {
        STensor20000493InputAtom::run(stensor20000493_ptr, dtensor10000184_tile_ptr + 512*(for_idx+1), thread_idx);
        STensor20000492InputAtom::run(stensor20000492_ptr, dtensor10000183_tile_ptr + 512*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000493_ptr, stensor20000493_async_copy_buf);
      SWAP(stensor20000492_ptr, stensor20000492_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000495Kernel::run(matmul_20000495_accum, stensor20000492_ptr, stensor20000493_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000495Kernel::write_back_mma_rC(stensor20000495_ptr, matmul_20000495_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000495OutputAtom::run(dtensor10000185_tile_ptr, stensor20000495_ptr, thread_idx);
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
    bfloat16_t *dtensor10000185 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000183 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000184 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(192, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 18560;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_30, cudaFuncAttributeMaxDynamicSharedMemorySize, 18560);
    custom_kernel_30<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000185, dtensor10000183, dtensor10000184);
  }
  {
    // OP type: kn_output_op
  }
}

