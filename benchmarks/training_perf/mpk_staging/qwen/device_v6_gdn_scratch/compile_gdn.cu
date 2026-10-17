// CPU NVCC harness only. This kernel is never launched by the compile check.
#include "original_gdn_scratch.cuh"
extern "C" __global__ void compile_original_qwen_FP32_GDN_MTP4(
    const __nv_bfloat16* qkv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* A_log, const __nv_bfloat16* dt_bias,
    const int* indices, const int* starts, const int* accepted,
    float* state, const __nv_bfloat16* gate,
    const __nv_bfloat16* norm, __nv_bfloat16* out) {
  extern __shared__ __align__(16) unsigned char scratch[];
  using namespace qwen_original_gdn_v6;
  GdnDecodeStrides strides{10240,48,48,6144,48*128*128};
  // Original H16/HV48, five target-query token slots, FP32 recurrent state,
  // BF16 dt_bias/norm, SiLU output gate. Real strides/config need GPU binding.
  original_gdn_post_conv_callback<float,3,false,98304>(qkv,a,b,A_log,dt_bias,
      indices,starts,accepted,state,gate,norm,out,16,48,5,
      kDtBiasBFloat16,true,0.08838834764831845f,1.e-6f,strides,0,0,scratch);
}
