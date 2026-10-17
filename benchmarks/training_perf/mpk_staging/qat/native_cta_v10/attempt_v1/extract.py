"""Surgical native-source extraction; no device execution or operand conversion."""
import argparse,difflib,hashlib,json
from pathlib import Path
NATIVE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_qat_device_v2/native_marlin/marlin_template.h')
SHA='972ffd66fdfb6781dad13daea1167981821a78b86a93d865baa2b3c3ed11cd19'
def extract():
    original=NATIVE.read_text()
    if hashlib.sha256(original.encode()).hexdigest()!=SHA:raise ValueError('Native template provenance mismatch')
    # Retain original licensing and all helpers/pipeline/warp-reduction expressions.
    text=original.replace('#define MARLIN_NAMESPACE_NAME marlin','#define MARLIN_NAMESPACE_NAME gemma31b_native_cta_v10')
    text=text.replace('gridDim.x','virtual_grid').replace('blockIdx.x','virtual_CTA')
    anchor='__global__ void Marlin(\n    const int4* __restrict__ A0,'
    assert text.count(anchor)==1
    text=text.replace(anchor,'__device__ __forceinline__ void original_CTA_partials(\n    const int4* __restrict__ A0,')
    anchor='    int max_shared_mem) {\n'
    guard='''    int max_shared_mem,
    int virtual_CTA, int virtual_grid,
    int const* __restrict__ tile_row_offsets,
    int4* __restrict__ original_FP32_partials) {
  static_assert(threads==128,"Native-selected256 variants remain unsupported");
  static_assert(a_type_id==vllm::kBFloat16.id() && c_type_id==vllm::kBFloat16.id(),"OriginalBF16A/output");
  static_assert(b_type_id==vllm::kU4B8.id() && s_type_id==vllm::kBFloat16.id(),"Originaloffset8/BF16scales");
  static_assert(thread_m_blocks==1 && m_block_size_8 && stages==4 && group_blocks==2 && !is_zp_float,"ExactoriginalB1/group32/nativepipeline");
  if(blockDim.x!=128 || blockDim.y!=1 || blockDim.z!=1 || prob_m!=1 ||
     virtual_grid<1 || virtual_CTA<0 || virtual_CTA>=virtual_grid ||
     has_bias || use_atomic_add || !use_fp32_reduce || lda!=prob_k) {
    asm volatile("trap;" ::: "memory");return;
  }
'''
    assert text.count(anchor)==1;text=text.replace(anchor,guard)
    start=text.index('      if (slice_count > 1 && !use_atomic_add) {',text.index('  // Main loop.'))
    end=text.index('      slice_row = 0;',start)
    removed=text[start:end]
    replacement='''      // Preserve post-native-CTA-reduction FP32 fragments before any global
      // arithmetic. V9 orders these rows by the original native slice_idx.
      constexpr int export_active_threads=32*tb_n_warps;
      constexpr int export_capacity=thread_m_blocks*16*thread_n_blocks*16/4;
      if(threadIdx.x<export_active_threads) {
        int4 const* original_fragments=reinterpret_cast<int4 const*>(&frag_c);
        int4* target=original_FP32_partials+
            (tile_row_offsets[slice_col]+slice_idx)*export_capacity;
        #pragma unroll
        for(int group=0;group<8;group+=2)
          target[export_active_threads*group+threadIdx.x]=original_fragments[group];
      }
      __syncthreads(); // All fragment exports complete before scratch/pipeline reuse.
'''
    text=text[:start]+replacement+text[end:]
    return original,text,removed
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);a=p.parse_args();old,new,removed=extract();a.output.write_text(new)
    patch=''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='native/marlin_template.h',tofile='native_cta_v10/original_CTA_partials.cuh'))
    a.output.with_suffix('.patch').write_text(patch)
    a.manifest.write_text(json.dumps(dict(native_path=str(NATIVE),native_sha256=SHA,output_sha256=hashlib.sha256(new.encode()).hexdigest(),patch_sha256=hashlib.sha256(patch.encode()).hexdigest(),removed_global_reduction_epilogue_source=removed,scope='128thread native CTA partials only; exact native epilogue remains separate; neverlaunch symbolic'),indent=2)+'\n')
