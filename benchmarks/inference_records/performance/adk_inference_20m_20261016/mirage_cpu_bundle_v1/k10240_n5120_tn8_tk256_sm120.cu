#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

static __device__ unsigned long long mirage_hits=0;
__global__ void __launch_bounds__(128) custom_kernel_12(bfloat16_t* __restrict__ dtensor10000077_ptr, bfloat16_t const* __restrict__ dtensor10000075_ptr, bfloat16_t const* __restrict__ dtensor10000076_ptr, bfloat16_t* __restrict__ mirage_last_input) {
  if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0) {
    if (threadIdx.x==0) atomicAdd(&mirage_hits, 1ULL);
    if (mirage_last_input) for (int i=threadIdx.x;i<10240;i+=blockDim.x) mirage_last_input[i]=dtensor10000075_ptr[i];
  }

  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000207_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000205_ptr = (bfloat16_t*)(buf + 5248);
  bfloat16_t *stensor20000205_ptr = (bfloat16_t*)(buf + 1152);
  bfloat16_t *stensor30000204_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor20000204_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000075 -> stensor 20000204
  const bfloat16_t *dtensor10000075_tile_ptr = dtensor10000075_ptr ;
  using DTensor10000075TileLayout = Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<10240>>>;
  using STensor20000204InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<256>>>, DTensor10000075TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000204_async_copy_buf = stensor30000204_ptr;
  // Copy for G->S: dtensor 10000076 -> stensor 20000205
  const bfloat16_t *dtensor10000076_tile_ptr = dtensor10000076_ptr  + blockIdx.x*8*10240;
  using DTensor10000076TileLayout = Layout<Shape<Int<256>, Int<8>>, Stride<Int<1>, Int<10240>>>;
  using STensor20000205InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<256>, Int<8>>, Stride<Int<1>, Int<256>>>{})), DTensor10000076TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000205_async_copy_buf = stensor30000205_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000207 -> dtensor 10000077
  bfloat16_t *dtensor10000077_tile_ptr = dtensor10000077_ptr  + blockIdx.x*8*1;
  using DTensor10000077TileLayout = Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<5120>>>;
  using STensor20000207OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000077TileLayout, Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<8>>>, NUM_THREADS>;
  
  
  
  using Matmul20000207LayoutA = Layout<Shape<Int<256>, Int<1>>, Stride<Int<1>, Int<256>>>;
  using Matmul20000207LayoutB = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<8>, Int<256>>, Stride<Int<256>, Int<1>>>{}));
  using Matmul20000207LayoutC = Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<8>>>;
  using Matmul20000207LayoutAAligned = Layout<Shape<Int<256>, Int<16>>, Stride<Int<1>, Int<256>>>;
  using Matmul20000207LayoutBAligned = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<16>, Int<256>>, Stride<Int<256>, Int<1>>>{}));
  using Matmul20000207Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<1>, _1>>, true, false, Matmul20000207LayoutA, Matmul20000207LayoutB, Matmul20000207LayoutC, Matmul20000207LayoutAAligned, Matmul20000207LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000207_accum = Matmul20000207Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000205InputAtom::run(stensor20000205_async_copy_buf, dtensor10000076_tile_ptr, thread_idx);
    STensor20000204InputAtom::run(stensor20000204_async_copy_buf, dtensor10000075_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 40; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 40) {
        STensor20000205InputAtom::run(stensor20000205_ptr, dtensor10000076_tile_ptr + 256*(for_idx+1), thread_idx);
        STensor20000204InputAtom::run(stensor20000204_ptr, dtensor10000075_tile_ptr + 256*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000205_ptr, stensor20000205_async_copy_buf);
      SWAP(stensor20000204_ptr, stensor20000204_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000207Kernel::run(matmul_20000207_accum, stensor20000204_ptr, stensor20000205_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000207Kernel::write_back_mma_rC(stensor20000207_ptr, matmul_20000207_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000207OutputAtom::run(dtensor10000077_tile_ptr, stensor20000207_ptr, thread_idx);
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
    bfloat16_t *dtensor10000077 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000075 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000076 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(640, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 9344;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_12, cudaFuncAttributeMaxDynamicSharedMemorySize, 9344);
    custom_kernel_12<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000077, dtensor10000075, dtensor10000076, (bfloat16_t*)buf);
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
