#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_4(bfloat16_t* __restrict__ dtensor10000029_ptr, bfloat16_t const* __restrict__ dtensor10000027_ptr, bfloat16_t const* __restrict__ dtensor10000028_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000079_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000077_ptr = (bfloat16_t*)(buf + 20608);
  bfloat16_t *stensor20000077_ptr = (bfloat16_t*)(buf + 4224);
  bfloat16_t *stensor30000076_ptr = (bfloat16_t*)(buf + 2176);
  bfloat16_t *stensor20000076_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000027 -> stensor 20000076
  const bfloat16_t *dtensor10000027_tile_ptr = dtensor10000027_ptr ;
  using DTensor10000027TileLayout = Layout<Shape<Int<1024>, Int<1>>, Stride<Int<1>, Int<10240>>>;
  using STensor20000076InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<1024>, Int<1>>, Stride<Int<1>, Int<1024>>>, DTensor10000027TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000076_async_copy_buf = stensor30000076_ptr;
  // Copy for G->S: dtensor 10000028 -> stensor 20000077
  const bfloat16_t *dtensor10000028_tile_ptr = dtensor10000028_ptr  + blockIdx.x*8*10240;
  using DTensor10000028TileLayout = Layout<Shape<Int<1024>, Int<8>>, Stride<Int<1>, Int<10240>>>;
  using STensor20000077InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 7>{}, Layout<Shape<Int<1024>, Int<8>>, Stride<Int<1>, Int<1024>>>{})), DTensor10000028TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000077_async_copy_buf = stensor30000077_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000079 -> dtensor 10000029
  bfloat16_t *dtensor10000029_tile_ptr = dtensor10000029_ptr  + blockIdx.x*8*1;
  using DTensor10000029TileLayout = Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<5120>>>;
  using STensor20000079OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000029TileLayout, Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<8>>>, NUM_THREADS>;
  
  
  
  using Matmul20000079LayoutA = Layout<Shape<Int<1024>, Int<1>>, Stride<Int<1>, Int<1024>>>;
  using Matmul20000079LayoutB = decltype(composition(Swizzle<3, 3, 7>{}, Layout<Shape<Int<8>, Int<1024>>, Stride<Int<1024>, Int<1>>>{}));
  using Matmul20000079LayoutC = Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<8>>>;
  using Matmul20000079LayoutAAligned = Layout<Shape<Int<1024>, Int<16>>, Stride<Int<1>, Int<1024>>>;
  using Matmul20000079LayoutBAligned = decltype(composition(Swizzle<3, 3, 7>{}, Layout<Shape<Int<16>, Int<1024>>, Stride<Int<1024>, Int<1>>>{}));
  using Matmul20000079Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<1>, _1>>, true, false, Matmul20000079LayoutA, Matmul20000079LayoutB, Matmul20000079LayoutC, Matmul20000079LayoutAAligned, Matmul20000079LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000079_accum = Matmul20000079Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000077InputAtom::run(stensor20000077_async_copy_buf, dtensor10000028_tile_ptr, thread_idx);
    STensor20000076InputAtom::run(stensor20000076_async_copy_buf, dtensor10000027_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 10; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 10) {
        STensor20000077InputAtom::run(stensor20000077_ptr, dtensor10000028_tile_ptr + 1024*(for_idx+1), thread_idx);
        STensor20000076InputAtom::run(stensor20000076_ptr, dtensor10000027_tile_ptr + 1024*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000077_ptr, stensor20000077_async_copy_buf);
      SWAP(stensor20000076_ptr, stensor20000076_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000079Kernel::run(matmul_20000079_accum, stensor20000076_ptr, stensor20000077_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000079Kernel::write_back_mma_rC(stensor20000079_ptr, matmul_20000079_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000079OutputAtom::run(dtensor10000029_tile_ptr, stensor20000079_ptr, thread_idx);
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
    bfloat16_t *dtensor10000029 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000027 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000028 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(640, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 36992;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_4, cudaFuncAttributeMaxDynamicSharedMemorySize, 36992);
    custom_kernel_4<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000029, dtensor10000027, dtensor10000028);
  }
  {
    // OP type: kn_output_op
  }
}

