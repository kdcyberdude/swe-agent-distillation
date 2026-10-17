
#include <cuda_runtime.h>
#include "element_unary.cuh"
static __device__ unsigned long long softcap_hits=0;
template<bool RECIPROCAL>
__global__ void softcap(void const* input,void* output,void* snapshot,int count) {
  using T=type::bfloat16_t;
  using OP=kernel::ElementUnaryOpType;
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i==0) atomicAdd(&softcap_hits,1ULL);
  if (i<count) {
    T value=static_cast<T const*>(input)[i];
    float scalar[3]={RECIPROCAL?1.0f/30.0f:30.0f,0.0f,30.0f};
    T result;
    if constexpr (RECIPROCAL)
      result=kernel::perform_element_unary_chain<T,OP::MULSCALAR,OP::TANH,OP::MULSCALAR>(value,scalar,0);
    else
      result=kernel::perform_element_unary_chain<T,OP::DIVSCALAR,OP::TANH,OP::MULSCALAR>(value,scalar,0);
    static_cast<T*>(output)[i]=result;
    if (i<262144) static_cast<T*>(snapshot)[i]=value;
  }
}
extern "C" __attribute__((visibility("default")))
int mirage_softcap(void const* x,void* y,void* snapshot,int count,int reciprocal,void* stream) {
  if (reciprocal) softcap<true><<<(count+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>(x,y,snapshot,count);
  else softcap<false><<<(count+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>(x,y,snapshot,count);
  return static_cast<int>(cudaGetLastError());
}
extern "C" __attribute__((visibility("default")))
int mirage_softcap_hits(unsigned long long* out,void* stream) {
  auto result=cudaMemcpyFromSymbolAsync(out,softcap_hits,sizeof(*out),0,cudaMemcpyDeviceToHost,static_cast<cudaStream_t>(stream));
  if (result!=cudaSuccess) return static_cast<int>(result);
  return static_cast<int>(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}
