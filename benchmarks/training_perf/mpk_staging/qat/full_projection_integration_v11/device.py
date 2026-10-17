"""Versioned native CTA row-pointer ABI and exact original BF16 epilogue."""
from pathlib import Path
import hashlib,json
V10=Path(__file__).parent.parent/'native_cta_v10/original_CTA_partials.cuh'
NATIVE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_qat_device_v2/native_marlin/marlin_template.h')
def generate():
    text=V10.read_text();old=text
    text=text.replace('original_CTA_partials(','original_CTA_rows_v11(')
    text=text.replace('int const* __restrict__ tile_row_offsets,\n    int4* __restrict__ original_FP32_partials)', 'int4* const* __restrict__ original_partial_rows, int expected_exports)')
    text=text.replace('  // Each threadblock processes one', '  int export_cursor=0;\n  // Each threadblock processes one',1)
    anchor='''        int4* target=original_FP32_partials+
            (tile_row_offsets[slice_col]+slice_idx)*export_capacity;'''
    assert text.count(anchor)==1
    # All threads follow the same native slice loop. No partial-row output is
    # selected by an unchecked GPU offset array.
    text=text.replace('''      if(threadIdx.x<export_active_threads) {''','''      if(export_cursor>=expected_exports) {asm volatile("trap;" ::: "memory");return;}
      if(threadIdx.x<export_active_threads) {''')
    text=text.replace(anchor,'        int4* target=original_partial_rows[export_cursor];')
    text=text.replace('      __syncthreads(); // All fragment exports complete', '      ++export_cursor;\n      __syncthreads(); // All fragment exports complete')
    end='\n}\n\n}  // namespace MARLIN_NAMESPACE_NAME\n\n#endif'
    assert text.count(end)==1
    text=text.replace(end,'\n  if(export_cursor!=expected_exports) {asm volatile("trap;" ::: "memory");return;}'+end)
    native=NATIVE.read_text();begin=native.index('  auto write_result =');finish=native.index('  // Start global fetch',begin)
    epilogue=native[begin:finish]
    pre='''// Native copyright/license is retained in gemma31b_native_cta_rows_v11.cuh.
#pragma once
#include "gemma31b_native_cta_rows_v11.cuh"
namespace marlin {
constexpr vllm::ScalarTypeId QAT_BF16_V11=vllm::kBFloat16.id();
constexpr vllm::ScalarTypeId QAT_U4B8_V11=vllm::kU4B8.id();
template<int TileN>
__device__ __forceinline__ void original_BF16_epilogue_v11(
    float const* reduced,int4* C,int prob_n,int slice_col) {
  static_assert(TileN==64 || TileN==128,"Original128 native tileN");
  constexpr int threads=128,thread_n_blocks=TileN/16,thread_m_blocks=1;
  constexpr bool m_block_size_8=true,is_a_8bit=false,has_zp=false,dequant_skip_flop=false;
  constexpr int group_blocks=2,tb_n_warps=thread_n_blocks/4;
  constexpr auto b_type=vllm::kU4B8,s_type=vllm::kBFloat16;
  using Cdtype=MarlinScalarType<QAT_BF16_V11>;
  using scalar_t=nv_bfloat16;using c_scalar_t=nv_bfloat16;using c_scalar_t2=nv_bfloat162;
  using FragC=typename Cdtype::FragC;using FragS=typename Cdtype::FragS;
  constexpr bool has_bias=false,use_atomic_add=false;
  constexpr int slice_count=1,prob_m=1;
  constexpr float global_scale_f32=1.f;
  extern __shared__ int4 sh[];int4* sh_red=sh;
  FragC frag_c[1][4][2];FragS frag_s[2][4],frag_bias[2][4];
  if(blockDim.x!=128 || blockDim.y!=1 || blockDim.z!=1 || prob_n%TileN || slice_col<0 || slice_col>=prob_n/TileN) {asm volatile("trap;" ::: "memory");return;}
  if(threadIdx.x<32*tb_n_warps) {
    #pragma unroll
    for(int group=0;group<8;group+=2)
      reinterpret_cast<int4*>(&frag_c)[group]=reinterpret_cast<int4 const*>(reduced)[group*(32*tb_n_warps)+threadIdx.x];
  }
'''
    return text,pre+epilogue+'  write_result(true);\n}\n} // namespace marlin\n',epilogue
if __name__=='__main__':
    here=Path(__file__).parent;a,b,e=generate();(here/'gemma31b_native_cta_rows_v11.cuh').write_text(a);(here/'gemma31b_native_epilogue_v11.cuh').write_text(b)
