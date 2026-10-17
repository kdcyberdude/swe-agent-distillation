#include "gemma4_attention.cuh"
extern "C" __global__ void gemma4_sliding(void const* q,void const* k,void const* v,int64_t const* p,void* o) {
 gemma4_mpk::decode_attention<256,512>(q,k,v,p,o,blockIdx.x);
}
extern "C" __global__ void gemma4_full(void const* q,void const* k,void const* v,int64_t const* p,void* o) {
 gemma4_mpk::decode_attention<512,0>(q,k,v,p,o,blockIdx.x);
}
extern "C" __global__ void gemma4_kv_owner256(void const* k,void const* v,int64_t const* p,void* kc,void* vc) {
 gemma4_mpk::owner_store<256>(k,v,p,kc,vc);
}
extern "C" __global__ void gemma4_kv_owner512(void const* k,void const* v,int64_t const* p,void* kc,void* vc) {
 gemma4_mpk::owner_store<512>(k,v,p,kc,vc);
}
