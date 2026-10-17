// CPU compilation only; never launched by a compile check.
#include "qwen_original_fp8.cuh"
extern "C" __global__ void compile_original_Qwen_FP8_M5_K128(
    const uint8_t* a,const uint8_t* w,const float* sa,const float* sw,__nv_bfloat16* y){
  qwen_original_fp8_v5::projection_n64<5,128>(a,w,sa,sw,y);
}
extern "C" __global__ void compile_original_Qwen_FP8_M5_fullK17408(
    const uint8_t* a,const uint8_t* w,const float* sa,const float* sw,__nv_bfloat16* y){
  qwen_original_fp8_v5::projection_n64<5,17408>(a,w,sa,sw,y);
}
