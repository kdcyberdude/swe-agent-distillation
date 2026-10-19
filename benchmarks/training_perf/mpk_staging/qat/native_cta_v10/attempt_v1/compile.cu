// CPU compiler harness only. No host launch or runtime initialization.
#include "original_CTA_partials.cuh"
namespace gemma31b_native_cta_v10 {
constexpr vllm::ScalarTypeId BF16_ID=vllm::kBFloat16.id();
constexpr vllm::ScalarTypeId U4B8_ID=vllm::kU4B8.id();
}
#define COMPILE_NATIVE_ENTRY(NAME,NBL,KBL) \
extern "C" __global__ void NAME(const int4* A,const int4* B,const int4* scales, \
 int4* unusedC,int4* output,const int* offsets,int N,int K,int virtualCTA,int grid) { \
 using namespace gemma31b_native_cta_v10; \
 original_CTA_partials<BF16_ID,U4B8_ID,BF16_ID,BF16_ID,128,1,NBL,KBL,true,4,2,false>( \
 A,B,unusedC,nullptr,nullptr,nullptr,scales,nullptr,nullptr,1,N,K,K,nullptr, \
 false,false,true,98304,virtualCTA,grid,offsets,output); }
COMPILE_NATIVE_ENTRY(native128_N64_K128,4,8)
COMPILE_NATIVE_ENTRY(native128_N128_K64,8,4)
