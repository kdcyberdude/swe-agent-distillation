#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_36(bfloat16_t* __restrict__ dtensor10000221_ptr, bfloat16_t const* __restrict__ dtensor10000219_ptr, bfloat16_t const* __restrict__ dtensor10000220_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000591_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000589_ptr = (bfloat16_t*)(buf + 17536);
  bfloat16_t *stensor20000589_ptr = (bfloat16_t*)(buf + 1152);
  bfloat16_t *stensor30000588_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor20000588_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000219 -> stensor 20000588
  const bfloat16_t *dtensor10000219_tile_ptr = dtensor10000219_ptr ;
  using DTensor10000219TileLayout = Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<5376>>>;
  using STensor20000588InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<256>>>, DTensor10000219TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000588_async_copy_buf = stensor30000588_ptr;
  // Copy for G->S: dtensor 10000220 -> stensor 20000589
  const bfloat16_t *dtensor10000220_tile_ptr = dtensor10000220_ptr  + blockIdx.x*32*5376;
  using DTensor10000220TileLayout = Layout<Shape<Int<256>, Int<32>>, Stride<Int<1>, Int<5376>>>;
  using STensor20000589InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<256>, Int<32>>, Stride<Int<1>, Int<256>>>{})), DTensor10000220TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000589_async_copy_buf = stensor30000589_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000591 -> dtensor 10000221
  bfloat16_t *dtensor10000221_tile_ptr = dtensor10000221_ptr  + blockIdx.x*32*1;
  using DTensor10000221TileLayout = Layout<Shape<Int<32>, Int<1>>, Stride<Int<1>, Int<65536>>>;
  using STensor20000591OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000221TileLayout, Layout<Shape<Int<32>, Int<1>>, Stride<Int<1>, Int<32>>>, NUM_THREADS>;
  
  
  
  using Matmul20000591LayoutA = Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<256>>>;
  using Matmul20000591LayoutB = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<32>, Int<256>>, Stride<Int<256>, Int<1>>>{}));
  using Matmul20000591LayoutC = Layout<Shape<Int<32>, Int<1>>, Stride<Int<1>, Int<32>>>;
  using Matmul20000591LayoutAAligned = Layout<Shape<Int<256>, Int<16>>, Stride<Int<1>, Int<256>>>;
  using Matmul20000591LayoutBAligned = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<32>, Int<256>>, Stride<Int<256>, Int<1>>>{}));
  using Matmul20000591Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<4>, _1>>, true, false, Matmul20000591LayoutA, Matmul20000591LayoutB, Matmul20000591LayoutC, Matmul20000591LayoutAAligned, Matmul20000591LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000591_accum = Matmul20000591Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000589InputAtom::run(stensor20000589_async_copy_buf, dtensor10000220_tile_ptr, thread_idx);
    STensor20000588InputAtom::run(stensor20000588_async_copy_buf, dtensor10000219_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 21; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 21) {
        STensor20000589InputAtom::run(stensor20000589_ptr, dtensor10000220_tile_ptr + 256*(for_idx+1), thread_idx);
        STensor20000588InputAtom::run(stensor20000588_ptr, dtensor10000219_tile_ptr + 256*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000589_ptr, stensor20000589_async_copy_buf);
      SWAP(stensor20000588_ptr, stensor20000588_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000591Kernel::run(matmul_20000591_accum, stensor20000588_ptr, stensor20000589_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000591Kernel::write_back_mma_rC(stensor20000591_ptr, matmul_20000591_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000591OutputAtom::run(dtensor10000221_tile_ptr, stensor20000591_ptr, thread_idx);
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
    bfloat16_t *dtensor10000221 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000219 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000220 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(2048, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 33920;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_36, cudaFuncAttributeMaxDynamicSharedMemorySize, 33920);
    custom_kernel_36<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000221, dtensor10000219, dtensor10000220);
  }
  {
    // OP type: kn_output_op
  }
}

