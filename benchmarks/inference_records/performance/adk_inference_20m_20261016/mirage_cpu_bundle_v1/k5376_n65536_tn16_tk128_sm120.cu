#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

static __device__ unsigned long long mirage_hits=0;
__global__ void __launch_bounds__(128) custom_kernel_6(bfloat16_t* __restrict__ dtensor10000041_ptr, bfloat16_t const* __restrict__ dtensor10000039_ptr, bfloat16_t const* __restrict__ dtensor10000040_ptr, bfloat16_t* __restrict__ mirage_last_input) {
  if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0) {
    if (threadIdx.x==0) atomicAdd(&mirage_hits, 1ULL);
    if (mirage_last_input) for (int i=threadIdx.x;i<5376;i+=blockDim.x) mirage_last_input[i]=dtensor10000039_ptr[i];
  }

  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20000111_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor30000109_ptr = (bfloat16_t*)(buf + 4736);
  bfloat16_t *stensor20000109_ptr = (bfloat16_t*)(buf + 640);
  bfloat16_t *stensor30000108_ptr = (bfloat16_t*)(buf + 384);
  bfloat16_t *stensor20000108_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000039 -> stensor 20000108
  const bfloat16_t *dtensor10000039_tile_ptr = dtensor10000039_ptr ;
  using DTensor10000039TileLayout = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<5376>>>;
  using STensor20000108InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>, DTensor10000039TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000108_async_copy_buf = stensor30000108_ptr;
  // Copy for G->S: dtensor 10000040 -> stensor 20000109
  const bfloat16_t *dtensor10000040_tile_ptr = dtensor10000040_ptr  + blockIdx.x*16*5376;
  using DTensor10000040TileLayout = Layout<Shape<Int<128>, Int<16>>, Stride<Int<1>, Int<5376>>>;
  using STensor20000109InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<128>, Int<16>>, Stride<Int<1>, Int<128>>>{})), DTensor10000040TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20000109_async_copy_buf = stensor30000109_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000111 -> dtensor 10000041
  bfloat16_t *dtensor10000041_tile_ptr = dtensor10000041_ptr  + blockIdx.x*16*1;
  using DTensor10000041TileLayout = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<65536>>>;
  using STensor20000111OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10000041TileLayout, Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<16>>>, NUM_THREADS>;
  
  
  
  using Matmul20000111LayoutA = Layout<Shape<Int<128>, Int<1>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000111LayoutB = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<16>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000111LayoutC = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<16>>>;
  using Matmul20000111LayoutAAligned = Layout<Shape<Int<128>, Int<16>>, Stride<Int<1>, Int<128>>>;
  using Matmul20000111LayoutBAligned = decltype(composition(Swizzle<3, 3, 4>{}, Layout<Shape<Int<16>, Int<128>>, Stride<Int<128>, Int<1>>>{}));
  using Matmul20000111Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<2>, _1>>, true, false, Matmul20000111LayoutA, Matmul20000111LayoutB, Matmul20000111LayoutC, Matmul20000111LayoutAAligned, Matmul20000111LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000111_accum = Matmul20000111Kernel::get_mma_rC(thread_idx);
  
  {
    STensor20000109InputAtom::run(stensor20000109_async_copy_buf, dtensor10000040_tile_ptr, thread_idx);
    STensor20000108InputAtom::run(stensor20000108_async_copy_buf, dtensor10000039_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 42; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 42) {
        STensor20000109InputAtom::run(stensor20000109_ptr, dtensor10000040_tile_ptr + 128*(for_idx+1), thread_idx);
        STensor20000108InputAtom::run(stensor20000108_ptr, dtensor10000039_tile_ptr + 128*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000109_ptr, stensor20000109_async_copy_buf);
      SWAP(stensor20000108_ptr, stensor20000108_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000111Kernel::run(matmul_20000111_accum, stensor20000108_ptr, stensor20000109_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000111Kernel::write_back_mma_rC(stensor20000111_ptr, matmul_20000111_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000111OutputAtom::run(dtensor10000041_tile_ptr, stensor20000111_ptr, thread_idx);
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
    bfloat16_t *dtensor10000041 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10000039 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000040 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(4096, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 8832;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_6, cudaFuncAttributeMaxDynamicSharedMemorySize, 8832);
    custom_kernel_6<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000041, dtensor10000039, dtensor10000040, (bfloat16_t*)buf);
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
