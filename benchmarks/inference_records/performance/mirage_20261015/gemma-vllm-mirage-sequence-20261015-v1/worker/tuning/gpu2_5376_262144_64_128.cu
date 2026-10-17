#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_35(bfloat16_t* __restrict__ dtensor10000215_ptr, bfloat16_t const* __restrict__ dtensor10000213_ptr, bfloat16_t const* __restrict__ dtensor10000214_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000575_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000573_ptr = (bfloat16_t*)(buf + 17024);
  bfloat16_t *stensor20000573_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor30000572_ptr = (bfloat16_t*)(buf + 384);
  bfloat16_t *stensor20000572_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000213 -> stensor 20000572
  const bfloat16_t *dtensor10000213_tile_ptr = dtensor10000213_ptr ;
  using DTensor10000213TileLayout = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<5376>>>;
  using STensor20000572InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>, DTensor10000213TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000572_async_copy_buf = stensor30000572_ptr;
  // Copy for G->S: dtensor 10000214 -> stensor 20000573
  const bfloat16_t *dtensor10000214_tile_ptr = dtensor10000214_ptr  + blockIdx.x*64*5376;
  using DTensor10000214TileLayout = Layout<Shape<Int<128>, Int<64>>, Stride<Int<1>, Int<5376>>>;
  using STensor20000573InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<128>, Int<64>>, Stride<Int<1>, Int<128>>>{})), DTensor10000214TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000573_async_copy_buf = stensor30000573_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000575 -> dtensor 10000215
  bfloat16_t *dtensor10000215_tile_ptr = dtensor10000215_ptr  + blockIdx.x*64*1;
  using DTensor10000215TileLayout = Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<65536>>>;
  using STensor20000575OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000215TileLayout, Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<64>>>, NUM_THREADS>;
  
  
  
  using Matmul20000575LayoutA = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000575LayoutB = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<64>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000575LayoutC = Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<64>>>;
  using Matmul20000575LayoutAAligned = Layout<Shape<Int<128>, Int<16>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000575LayoutBAligned = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<64>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000575Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<4>, _1>>, true, false, Matmul20000575LayoutA, Matmul20000575LayoutB, Matmul20000575LayoutC, Matmul20000575LayoutAAligned, Matmul20000575LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000575_accum = Matmul20000575Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000573InputAtom::run(stensor20000573_async_copy_buf, dtensor10000214_tile_ptr, thread_idx);
    STensor20000572InputAtom::run(stensor20000572_async_copy_buf, dtensor10000213_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 42; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 42) {
        STensor20000573InputAtom::run(stensor20000573_ptr, dtensor10000214_tile_ptr + 128*(for_idx+1), thread_idx);
        STensor20000572InputAtom::run(stensor20000572_ptr, dtensor10000213_tile_ptr + 128*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000573_ptr, stensor20000573_async_copy_buf);
      SWAP(stensor20000572_ptr, stensor20000572_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000575Kernel::run(matmul_20000575_accum, stensor20000572_ptr, stensor20000573_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000575Kernel::write_back_mma_rC(stensor20000575_ptr, matmul_20000575_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000575OutputAtom::run(dtensor10000215_tile_ptr, stensor20000575_ptr, thread_idx);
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
    bfloat16_t *dtensor10000215 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000213 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000214 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(1024, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 33408;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_35, cudaFuncAttributeMaxDynamicSharedMemorySize, 33408);
    custom_kernel_35<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000215, dtensor10000213, dtensor10000214);
  }
  {
    // OP type: kn_output_op
  }
}

