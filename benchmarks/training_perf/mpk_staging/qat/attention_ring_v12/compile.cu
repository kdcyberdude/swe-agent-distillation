// CPU nvcc instantiation only: no host entry or runtime/device calls/launches.
#include <cuda_runtime.h>
#include "gemma31b_attention.cuh"
#define PAIR(NAME,D,NK,W) \
extern "C" __global__ void owner_##NAME(void const* k,void const* v,int64_t const* p,void* K,void* V,int h){gemma31b_attention_ring_v12::store<D,NK>(k,v,p,K,V,h);} \
extern "C" __global__ void attention_##NAME(void const* q,void const* k,void const* v,int64_t const* p,void* o,int h){gemma31b_attention_ring_v12::attend<D,NK,W>(q,k,v,p,o,h);}
PAIR(sliding,256,16,1024)
PAIR(full,512,4,0)
