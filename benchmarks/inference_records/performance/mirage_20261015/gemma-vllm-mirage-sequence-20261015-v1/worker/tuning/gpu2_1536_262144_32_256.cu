#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_33(bfloat16_t* __restrict__ dtensor10000203_ptr, bfloat16_t const* __restrict__ dtensor10000201_ptr, bfloat16_t const* __restrict__ dtensor10000202_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000543_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000541_ptr = (bfloat16_t*)(buf + 17536);
  bfloat16_t *stensor20000541_ptr = (bfloat16_t*)(buf + 1152);
  bfloat16_t *stensor30000540_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor20000540_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000201 -> stensor 20000540
  const bfloat16_t *dtensor10000201_tile_ptr = dtensor10000201_ptr ;
  using DTensor10000201TileLayout = Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000540InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<256>>>, DTensor10000201TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000540_async_copy_buf = stensor30000540_ptr;
  // Copy for G->S: dtensor 10000202 -> stensor 20000541
  const bfloat16_t *dtensor10000202_tile_ptr = dtensor10000202_ptr  + blockIdx.x*32*1536;
  using DTensor10000202TileLayout = Layout<Shape<Int<256>, Int<32>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000541InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<256>, Int<32>>, Stride<Int<1>, Int<256>>>{})), DTensor10000202TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000541_async_copy_buf = stensor30000541_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000543 -> dtensor 10000203
  bfloat16_t *dtensor10000203_tile_ptr = dtensor10000203_ptr  + blockIdx.x*32*1;
  using DTensor10000203TileLayout = Layout<Shape<Int<32>, Int<1>>, Stride<Int<1>, Int<65536>>>;
  using STensor20000543OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000203TileLayout, Layout<Shape<Int<32>, Int<1>>, Stride<Int<1>, Int<32>>>, NUM_THREADS>;
  
  
  
  using Matmul20000543LayoutA = Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<256>>>;
  using Matmul20000543LayoutB = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<32>, Int<256>>, Stride<Int<256>, Int<1>>>{}));
  using Matmul20000543LayoutC = Layout<Shape<Int<32>, Int<1>>, Stride<Int<1>, Int<32>>>;
  using Matmul20000543LayoutAAligned = Layout<Shape<Int<256>, Int<16>>, Stride<Int<1>, Int<256>>>;
  using Matmul20000543LayoutBAligned = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<32>, Int<256>>, Stride<Int<256>, Int<1>>>{}));
  using Matmul20000543Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<4>, _1>>, true, false, Matmul20000543LayoutA, Matmul20000543LayoutB, Matmul20000543LayoutC, Matmul20000543LayoutAAligned, Matmul20000543LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000543_accum = Matmul20000543Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000541InputAtom::run(stensor20000541_async_copy_buf, dtensor10000202_tile_ptr, thread_idx);
    STensor20000540InputAtom::run(stensor20000540_async_copy_buf, dtensor10000201_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 6; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 6) {
        STensor20000541InputAtom::run(stensor20000541_ptr, dtensor10000202_tile_ptr + 256*(for_idx+1), thread_idx);
        STensor20000540InputAtom::run(stensor20000540_ptr, dtensor10000201_tile_ptr + 256*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000541_ptr, stensor20000541_async_copy_buf);
      SWAP(stensor20000540_ptr, stensor20000540_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000543Kernel::run(matmul_20000543_accum, stensor20000540_ptr, stensor20000541_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000543Kernel::write_back_mma_rC(stensor20000543_ptr, matmul_20000543_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000543OutputAtom::run(dtensor10000203_tile_ptr, stensor20000543_ptr, thread_idx);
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
    bfloat16_t *dtensor10000203 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000201 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000202 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(2048, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 33920;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_33, cudaFuncAttributeMaxDynamicSharedMemorySize, 33920);
    custom_kernel_33<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000203, dtensor10000201, dtensor10000202);
  }
  {
    // OP type: kn_output_op
  }
}

