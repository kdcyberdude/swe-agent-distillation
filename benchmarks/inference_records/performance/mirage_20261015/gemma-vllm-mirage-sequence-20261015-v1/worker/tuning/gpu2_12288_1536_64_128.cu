#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_25(bfloat16_t* __restrict__ dtensor10000155_ptr, bfloat16_t const* __restrict__ dtensor10000153_ptr, bfloat16_t const* __restrict__ dtensor10000154_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000415_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000413_ptr = (bfloat16_t*)(buf + 17024);
  bfloat16_t *stensor20000413_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor30000412_ptr = (bfloat16_t*)(buf + 384);
  bfloat16_t *stensor20000412_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000153 -> stensor 20000412
  const bfloat16_t *dtensor10000153_tile_ptr = dtensor10000153_ptr ;
  using DTensor10000153TileLayout = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000412InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>, DTensor10000153TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000412_async_copy_buf = stensor30000412_ptr;
  // Copy for G->S: dtensor 10000154 -> stensor 20000413
  const bfloat16_t *dtensor10000154_tile_ptr = dtensor10000154_ptr  + blockIdx.x*64*12288;
  using DTensor10000154TileLayout = Layout<Shape<Int<128>, Int<64>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000413InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<128>, Int<64>>, Stride<Int<1>, Int<128>>>{})), DTensor10000154TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000413_async_copy_buf = stensor30000413_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000415 -> dtensor 10000155
  bfloat16_t *dtensor10000155_tile_ptr = dtensor10000155_ptr  + blockIdx.x*64*1;
  using DTensor10000155TileLayout = Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000415OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000155TileLayout, Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<64>>>, NUM_THREADS>;
  
  
  
  using Matmul20000415LayoutA = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000415LayoutB = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<64>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000415LayoutC = Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<64>>>;
  using Matmul20000415LayoutAAligned = Layout<Shape<Int<128>, Int<16>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000415LayoutBAligned = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<64>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000415Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<4>, _1>>, true, false, Matmul20000415LayoutA, Matmul20000415LayoutB, Matmul20000415LayoutC, Matmul20000415LayoutAAligned, Matmul20000415LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000415_accum = Matmul20000415Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000413InputAtom::run(stensor20000413_async_copy_buf, dtensor10000154_tile_ptr, thread_idx);
    STensor20000412InputAtom::run(stensor20000412_async_copy_buf, dtensor10000153_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 96; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 96) {
        STensor20000413InputAtom::run(stensor20000413_ptr, dtensor10000154_tile_ptr + 128*(for_idx+1), thread_idx);
        STensor20000412InputAtom::run(stensor20000412_ptr, dtensor10000153_tile_ptr + 128*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000413_ptr, stensor20000413_async_copy_buf);
      SWAP(stensor20000412_ptr, stensor20000412_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000415Kernel::run(matmul_20000415_accum, stensor20000412_ptr, stensor20000413_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000415Kernel::write_back_mma_rC(stensor20000415_ptr, matmul_20000415_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000415OutputAtom::run(dtensor10000155_tile_ptr, stensor20000415_ptr, thread_idx);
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
    bfloat16_t *dtensor10000155 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000153 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000154 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(24, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 33408;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_25, cudaFuncAttributeMaxDynamicSharedMemorySize, 33408);
    custom_kernel_25<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000155, dtensor10000153, dtensor10000154);
  }
  {
    // OP type: kn_output_op
  }
}

