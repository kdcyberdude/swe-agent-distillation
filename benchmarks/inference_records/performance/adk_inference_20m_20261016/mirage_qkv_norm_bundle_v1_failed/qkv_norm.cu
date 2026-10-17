
#include <cuda_runtime.h>
#include "tasks/ampere/rmsnorm.cuh"
static __device__ unsigned long long norm_hits=0;
template<int D>
__global__ void qkv_norm(void const* input,void const* qw,void const* kw,void const* ones,
                        void* output,void* snapshot,int qheads,int kvheads,float eps) {
  int row=blockIdx.x;
  void const* weight=row<qheads?qw:(row<qheads+kvheads?kw:ones);
  auto x=static_cast<type::bfloat16_t const*>(input)+row*D;
  auto y=static_cast<type::bfloat16_t*>(output)+row*D;
  if (row==0 && threadIdx.x==0) atomicAdd(&norm_hits,1ULL);
  int group=row==0?0:(row==qheads?1:(row==qheads+kvheads?2:-1));
  if (group>=0) for (int i=threadIdx.x;i<D;i+=blockDim.x)
    static_cast<type::bfloat16_t*>(snapshot)[group*D+i]=x[i];
  kernel::rms_norm_impl<type::bfloat16_t,1,D,true>(x,weight,y,eps);
}
extern "C" __attribute__((visibility("default")))
int mirage_qkv_norm(void const* x,void const* qw,void const* kw,void const* ones,
                   void* y,void* snapshot,int d,int qheads,int kvheads,float eps,void* stream) {
  if (d==256) qkv_norm<256><<<qheads+2*kvheads,128,256*6+128,static_cast<cudaStream_t>(stream)>>>(x,qw,kw,ones,y,snapshot,qheads,kvheads,eps);
  else if (d==512) qkv_norm<512><<<qheads+2*kvheads,128,512*6+128,static_cast<cudaStream_t>(stream)>>>(x,qw,kw,ones,y,snapshot,qheads,kvheads,eps);
  else return static_cast<int>(cudaErrorInvalidValue);
  return static_cast<int>(cudaGetLastError());
}
extern "C" __attribute__((visibility("default")))
int mirage_qkv_hits(unsigned long long* out,void* stream) {
  cudaError_t result=cudaMemcpyFromSymbolAsync(out,norm_hits,sizeof(*out),0,cudaMemcpyDeviceToHost,static_cast<cudaStream_t>(stream));
  if (result!=cudaSuccess) return static_cast<int>(result);
  return static_cast<int>(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}
