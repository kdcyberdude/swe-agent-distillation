#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_16(bfloat16_t* __restrict__ dtensor10000101_ptr, bfloat16_t const* __restrict__ dtensor10000099_ptr, bfloat16_t const* __restrict__ dtensor10000100_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000271_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000269_ptr = (bfloat16_t*)(buf + 17024);
  bfloat16_t *stensor20000269_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor30000268_ptr = (bfloat16_t*)(buf + 384);
  bfloat16_t *stensor20000268_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000099 -> stensor 20000268
  const bfloat16_t *dtensor10000099_tile_ptr = dtensor10000099_ptr ;
  using DTensor10000099TileLayout = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<5376>>>;
  using STensor20000268InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>, DTensor10000099TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000268_async_copy_buf = stensor30000268_ptr;
  // Copy for G->S: dtensor 10000100 -> stensor 20000269
  const bfloat16_t *dtensor10000100_tile_ptr = dtensor10000100_ptr  + blockIdx.x*64*5376;
  using DTensor10000100TileLayout = Layout<Shape<Int<128>, Int<64>>, Stride<Int<1>, Int<5376>>>;
  using STensor20000269InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<128>, Int<64>>, Stride<Int<1>, Int<128>>>{})), DTensor10000100TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000269_async_copy_buf = stensor30000269_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000271 -> dtensor 10000101
  bfloat16_t *dtensor10000101_tile_ptr = dtensor10000101_ptr  + blockIdx.x*64*1;
  using DTensor10000101TileLayout = Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<65536>>>;
  using STensor20000271OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000101TileLayout, Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<64>>>, NUM_THREADS>;
  
  
  
  using Matmul20000271LayoutA = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000271LayoutB = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<64>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000271LayoutC = Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<64>>>;
  using Matmul20000271LayoutAAligned = Layout<Shape<Int<128>, Int<16>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000271LayoutBAligned = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<64>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000271Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<4>, _1>>, true, false, Matmul20000271LayoutA, Matmul20000271LayoutB, Matmul20000271LayoutC, Matmul20000271LayoutAAligned, Matmul20000271LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000271_accum = Matmul20000271Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000269InputAtom::run(stensor20000269_async_copy_buf, dtensor10000100_tile_ptr, thread_idx);
    STensor20000268InputAtom::run(stensor20000268_async_copy_buf, dtensor10000099_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 42; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 42) {
        STensor20000269InputAtom::run(stensor20000269_ptr, dtensor10000100_tile_ptr + 128*(for_idx+1), thread_idx);
        STensor20000268InputAtom::run(stensor20000268_ptr, dtensor10000099_tile_ptr + 128*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000269_ptr, stensor20000269_async_copy_buf);
      SWAP(stensor20000268_ptr, stensor20000268_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000271Kernel::run(matmul_20000271_accum, stensor20000268_ptr, stensor20000269_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000271Kernel::write_back_mma_rC(stensor20000271_ptr, matmul_20000271_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000271OutputAtom::run(dtensor10000101_tile_ptr, stensor20000271_ptr, thread_idx);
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
    bfloat16_t *dtensor10000101 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000099 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000100 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(1024, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 33408;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_16, cudaFuncAttributeMaxDynamicSharedMemorySize, 33408);
    custom_kernel_16<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000101, dtensor10000099, dtensor10000100);
  }
  {
    // OP type: kn_output_op
  }
}

