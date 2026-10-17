#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cassert>
#include <cmath>
#include <cstdint>
#include "tasks/common/bfloat16.h"
namespace control {
#include "control.cuh"
}
namespace candidate {
#include "attention.cuh"
}

template<int D,int W,bool OPT>
__global__ void operation(void const* q,void const* k,void const* v,int64_t const* p,void* out) {
  if constexpr(OPT) candidate::gemma4_mpk::decode_attention<D,W>(q,k,v,p,out,blockIdx.x);
  else control::gemma4_mpk::decode_attention<D,W>(q,k,v,p,out,blockIdx.x);
}

void run(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor p,torch::Tensor out,int64_t opt) {
  auto d=q.size(1);
  TORCH_CHECK(q.is_cuda() && q.scalar_type()==torch::kBFloat16 && q.dim()==2 && q.size(0)==8 && (d==256 || d==512));
  for(auto t:{q,k,v,out}) TORCH_CHECK(t.device()==q.device() && t.scalar_type()==torch::kBFloat16 && t.is_contiguous());
  TORCH_CHECK(k.sizes()==v.sizes() && k.dim()==2 && k.size(0)==32768 && k.size(1)==d && out.sizes()==q.sizes());
  TORCH_CHECK(p.device()==q.device() && p.scalar_type()==torch::kInt64 && p.numel()==1 && p.is_contiguous() && (opt==0 || opt==1));
  c10::cuda::CUDAGuard guard(q.device());
  auto stream=c10::cuda::getCurrentCUDAStream();
  if(d==256) {
    if(opt) operation<256,512,true><<<8,128,0,stream>>>(q.data_ptr(),k.data_ptr(),v.data_ptr(),p.data_ptr<int64_t>(),out.data_ptr());
    else operation<256,512,false><<<8,128,0,stream>>>(q.data_ptr(),k.data_ptr(),v.data_ptr(),p.data_ptr<int64_t>(),out.data_ptr());
  } else {
    if(opt) operation<512,0,true><<<8,128,0,stream>>>(q.data_ptr(),k.data_ptr(),v.data_ptr(),p.data_ptr<int64_t>(),out.data_ptr());
    else operation<512,0,false><<<8,128,0,stream>>>(q.data_ptr(),k.data_ptr(),v.data_ptr(),p.data_ptr<int64_t>(),out.data_ptr());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
