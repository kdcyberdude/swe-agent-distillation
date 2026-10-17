#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

static __device__ unsigned long long mirage_hits=0;
__global__ void __launch_bounds__(128) custom_kernel_0(bfloat16_t* __restrict__ dtensor10000005_ptr, bfloat16_t const* __restrict__ dtensor10000003_ptr, bfloat16_t const* __restrict__ dtensor10000004_ptr, bfloat16_t* __restrict__ mirage_last_input) {
  if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0) {
    if (threadIdx.x==0) atomicAdd(&mirage_hits, 1ULL);
    if (mirage_last_input) for (int i=threadIdx.x;i<1536;i+=blockDim.x) mirage_last_input[i]=dtensor10000003_ptr[i];
  }

  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000015_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000013_ptr = (bfloat16_t*)(buf + 17024);
  bfloat16_t *stensor20000013_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor30000012_ptr = (bfloat16_t*)(buf + 384);
  bfloat16_t *stensor20000012_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000003 -> stensor 20000012
  const bfloat16_t *dtensor10000003_tile_ptr = dtensor10000003_ptr ;
  using DTensor10000003TileLayout = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000012InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>, DTensor10000003TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000012_async_copy_buf = stensor30000012_ptr;
  // Copy for G->S: dtensor 10000004 -> stensor 20000013
  const bfloat16_t *dtensor10000004_tile_ptr = dtensor10000004_ptr  + blockIdx.x*64*1536;
  using DTensor10000004TileLayout = Layout<Shape<Int<128>, Int<64>>, Stride<Int<1>, Int<1536>>>;
  using STensor20000013InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<128>, Int<64>>, Stride<Int<1>, Int<128>>>{})), DTensor10000004TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000013_async_copy_buf = stensor30000013_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000015 -> dtensor 10000005
  bfloat16_t *dtensor10000005_tile_ptr = dtensor10000005_ptr  + blockIdx.x*64*1;
  using DTensor10000005TileLayout = Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<1>>>;
  using STensor20000015OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000005TileLayout, Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<1>>>, NUM_THREADS>;
  
  
  
  using Matmul20000015LayoutA = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000015LayoutB = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<64>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000015LayoutC = Layout<Shape<Int<64>, Int<1>>, Stride<Int<1>, Int<1>>>;
  using Matmul20000015LayoutAAligned = Layout<Shape<Int<128>, Int<16>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000015LayoutBAligned = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<64>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000015Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<4>, _1>>, true, false, Matmul20000015LayoutA, Matmul20000015LayoutB, Matmul20000015LayoutC, Matmul20000015LayoutAAligned, Matmul20000015LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000015_accum = Matmul20000015Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000013InputAtom::run(stensor20000013_async_copy_buf, dtensor10000004_tile_ptr, thread_idx);
    STensor20000012InputAtom::run(stensor20000012_async_copy_buf, dtensor10000003_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 12; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 12) {
        STensor20000013InputAtom::run(stensor20000013_ptr, dtensor10000004_tile_ptr + 128*(for_idx+1), thread_idx);
        STensor20000012InputAtom::run(stensor20000012_ptr, dtensor10000003_tile_ptr + 128*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000013_ptr, stensor20000013_async_copy_buf);
      SWAP(stensor20000012_ptr, stensor20000012_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000015Kernel::run(matmul_20000015_accum, stensor20000012_ptr, stensor20000013_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000015Kernel::write_back_mma_rC(stensor20000015_ptr, matmul_20000015_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000015OutputAtom::run(dtensor10000005_tile_ptr, stensor20000015_ptr, thread_idx);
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
    bfloat16_t *dtensor10000005 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000003 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000004 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(192, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 33408;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_0, cudaFuncAttributeMaxDynamicSharedMemorySize, 33408);
    custom_kernel_0<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000005, dtensor10000003, dtensor10000004, (bfloat16_t*)buf);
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
