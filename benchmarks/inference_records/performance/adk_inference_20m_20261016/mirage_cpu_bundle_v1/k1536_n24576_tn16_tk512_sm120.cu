#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

static __device__ unsigned long long mirage_hits=0;
__global__ void __launch_bounds__(128) custom_kernel_1(bfloat16_t* __restrict__ dtensor10000011_ptr, bfloat16_t const* __restrict__ dtensor10000009_ptr, bfloat16_t const* __restrict__ dtensor10000010_ptr, bfloat16_t* __restrict__ mirage_last_input) {
  if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0) {
    if (threadIdx.x==0) atomicAdd(&mirage_hits, 1ULL);
    if (mirage_last_input) for (int i=threadIdx.x;i<1536;i+=blockDim.x) mirage_last_input[i]=dtensor10000009_ptr[i];
  }

  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000031_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000029_ptr = (bfloat16_t*)(buf + 18560);
  bfloat16_t *stensor20000029_ptr = (bfloat16_t*)(buf + 2176);
  bfloat16_t *stensor30000028_ptr = (bfloat16_t*)(buf + 1152);
  bfloat16_t *stensor20000028_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000009 -> stensor 20000028
  const bfloat16_t *dtensor10000009_tile_ptr = dtensor10000009_ptr ;
  using DTensor10000009TileLayout = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000028InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>, DTensor10000009TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000028_async_copy_buf = stensor30000028_ptr;
  // Copy for G->S: dtensor 10000010 -> stensor 20000029
  const bfloat16_t *dtensor10000010_tile_ptr = dtensor10000010_ptr  + blockIdx.x*16*1536;
  using DTensor10000010TileLayout = Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000029InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<512>>>{})), DTensor10000010TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000029_async_copy_buf = stensor30000029_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000031 -> dtensor 10000011
  bfloat16_t *dtensor10000011_tile_ptr = dtensor10000011_ptr  + blockIdx.x*16*1;
  using DTensor10000011TileLayout = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<1>>>;
  using STensor20000031OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000011TileLayout, Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<1>>>, NUM_THREADS>;
  
  
  
  using Matmul20000031LayoutA = Layout<Shape<Int<512>, Int<1>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000031LayoutB = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<16>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000031LayoutC = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<1>>>;
  using Matmul20000031LayoutAAligned = Layout<Shape<Int<512>, Int<16>>, Stride<Int<1>, Int<512>>>;
  using Matmul20000031LayoutBAligned = decltype(composition(Swizzle<3, 3, 6>{}, Layout<Shape<Int<16>, Int<512>>, Stride<Int<512>, Int<1>>>{}));
  using Matmul20000031Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<2>, _1>>, true, false, Matmul20000031LayoutA, Matmul20000031LayoutB, Matmul20000031LayoutC, Matmul20000031LayoutAAligned, Matmul20000031LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000031_accum = Matmul20000031Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000029InputAtom::run(stensor20000029_async_copy_buf, dtensor10000010_tile_ptr, thread_idx);
    STensor20000028InputAtom::run(stensor20000028_async_copy_buf, dtensor10000009_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 3; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 3) {
        STensor20000029InputAtom::run(stensor20000029_ptr, dtensor10000010_tile_ptr + 512*(for_idx+1), thread_idx);
        STensor20000028InputAtom::run(stensor20000028_ptr, dtensor10000009_tile_ptr + 512*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000029_ptr, stensor20000029_async_copy_buf);
      SWAP(stensor20000028_ptr, stensor20000028_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000031Kernel::run(matmul_20000031_accum, stensor20000028_ptr, stensor20000029_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000031Kernel::write_back_mma_rC(stensor20000031_ptr, matmul_20000031_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000031OutputAtom::run(dtensor10000011_tile_ptr, stensor20000031_ptr, thread_idx);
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
    bfloat16_t *dtensor10000011 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000009 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000010 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(1536, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 34944;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_1, cudaFuncAttributeMaxDynamicSharedMemorySize, 34944);
    custom_kernel_1<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000011, dtensor10000009, dtensor10000010, (bfloat16_t*)buf);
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
