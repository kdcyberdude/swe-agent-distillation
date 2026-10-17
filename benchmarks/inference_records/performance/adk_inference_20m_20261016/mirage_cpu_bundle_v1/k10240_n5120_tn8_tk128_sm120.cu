#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

static __device__ unsigned long long mirage_hits=0;
__global__ void __launch_bounds__(128) custom_kernel_10(bfloat16_t* __restrict__ dtensor10000065_ptr, bfloat16_t const* __restrict__ dtensor10000063_ptr, bfloat16_t const* __restrict__ dtensor10000064_ptr, bfloat16_t* __restrict__ mirage_last_input) {
  if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0) {
    if (threadIdx.x==0) atomicAdd(&mirage_hits, 1ULL);
    if (mirage_last_input) for (int i=threadIdx.x;i<10240;i+=blockDim.x) mirage_last_input[i]=dtensor10000063_ptr[i];
  }

  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000175_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000173_ptr = (bfloat16_t*)(buf + 2688);
  bfloat16_t *stensor20000173_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor30000172_ptr = (bfloat16_t*)(buf + 384);
  bfloat16_t *stensor20000172_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000063 -> stensor 20000172
  const bfloat16_t *dtensor10000063_tile_ptr = dtensor10000063_ptr ;
  using DTensor10000063TileLayout = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<10240>>>;
  using STensor20000172InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>, DTensor10000063TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000172_async_copy_buf = stensor30000172_ptr;
  // Copy for G->S: dtensor 10000064 -> stensor 20000173
  const bfloat16_t *dtensor10000064_tile_ptr = dtensor10000064_ptr  + blockIdx.x*8*10240;
  using DTensor10000064TileLayout = Layout<Shape<Int<128>, Int<8>>, Stride<Int<1>, Int<10240>>>;
  using STensor20000173InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<128>, Int<8>>, Stride<Int<1>, Int<128>>>{})), DTensor10000064TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000173_async_copy_buf = stensor30000173_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000175 -> dtensor 10000065
  bfloat16_t *dtensor10000065_tile_ptr = dtensor10000065_ptr  + blockIdx.x*8*1;
  using DTensor10000065TileLayout = Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<5120>>>;
  using STensor20000175OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000065TileLayout, Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<8>>>, NUM_THREADS>;
  
  
  
  using Matmul20000175LayoutA = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000175LayoutB = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<8>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000175LayoutC = Layout<Shape<Int<8>, Int<1>>, Stride<Int<1>, Int<8>>>;
  using Matmul20000175LayoutAAligned = Layout<Shape<Int<128>, Int<16>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000175LayoutBAligned = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<16>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000175Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<1>, _1>>, true, false, Matmul20000175LayoutA, Matmul20000175LayoutB, Matmul20000175LayoutC, Matmul20000175LayoutAAligned, Matmul20000175LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000175_accum = Matmul20000175Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000173InputAtom::run(stensor20000173_async_copy_buf, dtensor10000064_tile_ptr, thread_idx);
    STensor20000172InputAtom::run(stensor20000172_async_copy_buf, dtensor10000063_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 80; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 80) {
        STensor20000173InputAtom::run(stensor20000173_ptr, dtensor10000064_tile_ptr + 128*(for_idx+1), thread_idx);
        STensor20000172InputAtom::run(stensor20000172_ptr, dtensor10000063_tile_ptr + 128*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000173_ptr, stensor20000173_async_copy_buf);
      SWAP(stensor20000172_ptr, stensor20000172_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000175Kernel::run(matmul_20000175_accum, stensor20000172_ptr, stensor20000173_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000175Kernel::write_back_mma_rC(stensor20000175_ptr, matmul_20000175_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000175OutputAtom::run(dtensor10000065_tile_ptr, stensor20000175_ptr, thread_idx);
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
    bfloat16_t *dtensor10000065 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000063 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000064 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(640, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 4736;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_10, cudaFuncAttributeMaxDynamicSharedMemorySize, 4736);
    custom_kernel_10<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000065, dtensor10000063, dtensor10000064, (bfloat16_t*)buf);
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
