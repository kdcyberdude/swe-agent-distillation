#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

static __device__ unsigned long long mirage_hits=0;
__global__ void __launch_bounds__(128) custom_kernel_2(bfloat16_t* __restrict__ dtensor10000017_ptr, bfloat16_t const* __restrict__ dtensor10000015_ptr, bfloat16_t const* __restrict__ dtensor10000016_ptr, bfloat16_t* __restrict__ mirage_last_input) {
  if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0) {
    if (threadIdx.x==0) atomicAdd(&mirage_hits, 1ULL);
    if (mirage_last_input) for (int i=threadIdx.x;i<12288;i+=blockDim.x) mirage_last_input[i]=dtensor10000015_ptr[i];
  }

  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000047_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000045_ptr = (bfloat16_t*)(buf + 20608);
  bfloat16_t *stensor20000045_ptr = (bfloat16_t*)(buf + 4224);
  bfloat16_t *stensor30000044_ptr = (bfloat16_t*)(buf + 2176);
  bfloat16_t *stensor20000044_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000015 -> stensor 20000044
  const bfloat16_t *dtensor10000015_tile_ptr = dtensor10000015_ptr ;
  using DTensor10000015TileLayout = Layout<Shape<Int<1024>, Int<1>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000044InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<1024>, Int<1>>, Stride<Int<1>, Int<1024>>>, DTensor10000015TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000044_async_copy_buf = stensor30000044_ptr;
  // Copy for G->S: dtensor 10000016 -> stensor 20000045
  const bfloat16_t *dtensor10000016_tile_ptr = dtensor10000016_ptr  + blockIdx.x*8*12288;
  using DTensor10000016TileLayout = Layout<Shape<Int<1024>, Int<8>>, Stride<Int<1>, Int<12288>>>;
  using STensor20000045InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 7>{}, Layout<Shape<Int<1024>, Int<8>>, Stride<Int<1>, Int<1024>>>{})), DTensor10000016TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000045_async_copy_buf = stensor30000045_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000047 -> dtensor 10000017
  bfloat16_t *dtensor10000017_tile_ptr = dtensor10000017_ptr  + blockIdx.x*8*1;
  using DTensor10000017TileLayout = Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000047OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000017TileLayout, Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<8>>>, NUM_THREADS>;
  
  
  
  using Matmul20000047LayoutA = Layout<Shape<Int<1024>, Int<1>>, Stride<Int<1>, Int<1024>>>;
  using Matmul20000047LayoutB = decltype(composition(Swizzle<3, 3, 7>{}, Layout<Shape<Int<8>, Int<1024>>, Stride<Int<1024>, Int<1>>>{}));
  using Matmul20000047LayoutC = Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<8>>>;
  using Matmul20000047LayoutAAligned = Layout<Shape<Int<1024>, Int<16>>, Stride<Int<1>, Int<1024>>>;
  using Matmul20000047LayoutBAligned = decltype(composition(Swizzle<3, 3, 7>{}, Layout<Shape<Int<16>, Int<1024>>, Stride<Int<1024>, Int<1>>>{}));
  using Matmul20000047Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<1>, _1>>, true, false, Matmul20000047LayoutA, Matmul20000047LayoutB, Matmul20000047LayoutC, Matmul20000047LayoutAAligned, Matmul20000047LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000047_accum = Matmul20000047Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000045InputAtom::run(stensor20000045_async_copy_buf, dtensor10000016_tile_ptr, thread_idx);
    STensor20000044InputAtom::run(stensor20000044_async_copy_buf, dtensor10000015_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 12; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 12) {
        STensor20000045InputAtom::run(stensor20000045_ptr, dtensor10000016_tile_ptr + 1024*(for_idx+1), thread_idx);
        STensor20000044InputAtom::run(stensor20000044_ptr, dtensor10000015_tile_ptr + 1024*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000045_ptr, stensor20000045_async_copy_buf);
      SWAP(stensor20000044_ptr, stensor20000044_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000047Kernel::run(matmul_20000047_accum, stensor20000044_ptr, stensor20000045_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000047Kernel::write_back_mma_rC(stensor20000047_ptr, matmul_20000047_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000047OutputAtom::run(dtensor10000017_tile_ptr, stensor20000047_ptr, thread_idx);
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
    bfloat16_t *dtensor10000017 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000015 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000016 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(192, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 36992;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_2, cudaFuncAttributeMaxDynamicSharedMemorySize, 36992);
    custom_kernel_2<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000017, dtensor10000015, dtensor10000016, (bfloat16_t*)buf);
  }
  {
    // OP type: kn_output_op
  }
}



extern "C" __attribute__((visibility("default")))
int mirage_launch(void const* x, void const* weight, void* y, void* last_input, cudaStream_t stream) {
  execute_mugraph({x,weight},{y},last_input,stream,nullptr);
  return static_cast<int>(cudaGetLastError());
}

extern "C" __attribute__((visibility("default")))
int mirage_read_hits(unsigned long long* out, cudaStream_t stream) {
  cudaError_t result=cudaMemcpyFromSymbolAsync(out,mirage_hits,sizeof(*out),0,cudaMemcpyDeviceToHost,stream);
  if (result!=cudaSuccess) return static_cast<int>(result);
  return static_cast<int>(cudaStreamSynchronize(stream));
}
