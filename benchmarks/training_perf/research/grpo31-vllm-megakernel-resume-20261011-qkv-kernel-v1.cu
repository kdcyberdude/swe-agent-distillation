// Default-off native-IR RMS + standard CUDA NeoX RoPE operation. No KV-cache writes.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cub/cub.cuh>
#if CUB_VERSION >= 200800
#include <cuda/std/functional>
using AddOp = cuda::std::plus<>;
#else
using AddOp = cub::Sum;
#endif

__global__ void qkv_norm_rope(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ qw,
    const __nv_bfloat16* __restrict__ kw,
    const __nv_bfloat16* __restrict__ cache,
    const int64_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ qo,
    __nv_bfloat16* __restrict__ ko,
    __nv_bfloat16* __restrict__ vo,
    int Q, int KV, int D, int R, float eps) {
  using Reduce = cub::BlockReduce<float,256>;
  __shared__ typename Reduce::TempStorage storage;
  __shared__ float inv;
  __shared__ __nv_bfloat16 normalized[512];
  int row=blockIdx.y, head=blockIdx.x;
  int kind=head<Q?0:(head<Q+KV?1:2);
  int local=head-(kind==0?0:(kind==1?Q:Q+KV));
  int width=(Q+2*KV)*D;
  const __nv_bfloat16* src=input+row*width+head*D;
  float variance=0.f;
  for(int j=threadIdx.x;j<D;j+=256){float x=__bfloat162float(src[j]);variance+=x*x;}
  variance=Reduce(storage).Reduce(variance,AddOp{});
  if(threadIdx.x==0)inv=rsqrtf(variance/D+eps);
  __syncthreads();
  for(int j=threadIdx.x;j<D;j+=256){
    // Native IR mandatory round BEFORE learned weight multiplication.
    __nv_bfloat16 n=__float2bfloat16_rn(__bfloat162float(src[j])*inv);
    if(kind<2){float w=__bfloat162float((kind==0?qw:kw)[j]);n=__float2bfloat16_rn(__bfloat162float(n)*w);}
    normalized[j]=n;
  }
  __syncthreads();
  __nv_bfloat16* dst=(kind==0?qo:(kind==1?ko:vo))+(row*(kind==0?Q:KV)+local)*D;
  int64_t pos=positions[row];
  for(int j=threadIdx.x;j<D;j+=256){
    float value=__bfloat162float(normalized[j]);
    if(kind<2 && j<R){
      if(pos<0 || pos>=32768){dst[j]=__float2bfloat16_rn(__int_as_float(0x7fc00000));continue;}
      int half=R/2, index=j%half, partner=j<half?j+half:j-half;
      float other=__bfloat162float(normalized[partner]);
      float c=__bfloat162float(cache[pos*R+index]);
      float s=__bfloat162float(cache[pos*R+half+index]);
      // Standard CUDA rotary path computes products/add in float then rounds once.
      value=j<half?value*c-other*s:value*c+other*s;
    }
    dst[j]=__float2bfloat16_rn(value);
  }
}
extern "C" int launch_qkv(const void* input,const void* qw,const void* kw,const void* cache,
    const void* positions,void* qo,void* ko,void* vo,int M,int Q,int KV,int D,int R,float eps,void* stream){
  bool geometry=(D==256 && R==256 && ((Q==32&&KV==16)||(Q==16&&KV==8))) ||
                (D==512 && R==128 && ((Q==32&&KV==4)||(Q==16&&KV==2)));
  if((M!=1&&M!=2)||!geometry)return int(cudaErrorInvalidValue);
  qkv_norm_rope<<<dim3(Q+2*KV,M),256,0,static_cast<cudaStream_t>(stream)>>>(
    static_cast<const __nv_bfloat16*>(input),static_cast<const __nv_bfloat16*>(qw),
    static_cast<const __nv_bfloat16*>(kw),static_cast<const __nv_bfloat16*>(cache),static_cast<const int64_t*>(positions),
    static_cast<__nv_bfloat16*>(qo),static_cast<__nv_bfloat16*>(ko),static_cast<__nv_bfloat16*>(vo),Q,KV,D,R,eps);
  return int(cudaGetLastError());
}
