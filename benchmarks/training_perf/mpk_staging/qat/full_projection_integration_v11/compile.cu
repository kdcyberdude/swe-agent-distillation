// CPU-only compiler harness. These entries are never launched.
#include "gemma31b_native_epilogue_v11.cuh"
#include "../full_projection_tasks_v9/ordered_reduce.cuh"
extern "C" __global__ void native_CTA_rows_v11_N64(const int4* A,const int4* B,const int4* scales,int4* C,int4* row0,int4* row1,int N,int K,int cta,int grid,int count) {
  int4* rows[]={row0,row1};
  marlin::original_CTA_rows_v11<marlin::QAT_BF16_V11,marlin::QAT_U4B8_V11,marlin::QAT_BF16_V11,marlin::QAT_BF16_V11,128,1,4,8,true,4,2,false>(A,B,C,nullptr,nullptr,nullptr,scales,nullptr,nullptr,1,N,K,K,nullptr,false,false,true,98304,cta,grid,rows,count);
}
extern "C" __global__ void native_epilogue_v11_N64(const float* reduced,int4* output,int stride) {
  marlin::original_BF16_epilogue_v11<64>(reduced,output,stride,0);
}
extern "C" __global__ void native_epilogue_v11_N128(const float* reduced,int4* output,int stride) {
  marlin::original_BF16_epilogue_v11<128>(reduced,output,stride,0);
}
extern "C" __global__ void native_reducer_v11_N64(const float* partials,float* reduced) {
  gemma31b_native_reduce_v9::ordered_fp32_fragments<64,6>(partials,reduced);
}
