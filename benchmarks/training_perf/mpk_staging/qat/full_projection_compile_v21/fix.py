"""Exact native static-constexpr type metadata; no model arithmetic changes."""
from pathlib import Path
import argparse,difflib,hashlib,json
BASE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v7/source')
REL='include/mirage/persistent_kernel/tasks/ampere/gemma31b_native_epilogue_v11.cuh'
NATIVE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_qat_device_v2/native_marlin/marlin_template.h')
BEFORE='  constexpr auto b_type=vllm::kU4B8,s_type=vllm::kBFloat16;\n'
AFTER='  static constexpr auto b_type=vllm::ScalarType::from_id(QAT_U4B8_V11);\n  static constexpr auto s_type=vllm::ScalarType::from_id(QAT_BF16_V11);\n'
def fix(text):
    original=NATIVE.read_text()
    if hashlib.sha256(original.encode()).hexdigest()!='972ffd66fdfb6781dad13daea1167981821a78b86a93d865baa2b3c3ed11cd19':raise ValueError('Original native source changed')
    for declaration in ('  static constexpr auto b_type = vllm::ScalarType::from_id(b_type_id);','  static constexpr auto s_type = vllm::ScalarType::from_id(s_type_id);'):
        if declaration not in original:raise ValueError('Exact native type metadata pattern changed')
    if text.count(BEFORE)!=1:raise ValueError('Exact epilogue constant declaration changed')
    return text.replace(BEFORE,AFTER)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--patch',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);a=p.parse_args();old=(BASE/REL).read_text();new=fix(old)
    content=''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+REL,tofile='b/'+REL));a.patch.write_text(content)
    a.receipt.write_text(json.dumps(dict(base=str(BASE),header=str(BASE/REL),header_before_sha256=hashlib.sha256(old.encode()).hexdigest(),header_after_sha256=hashlib.sha256(new.encode()).hexdigest(),patch_sha256=hashlib.sha256(content.encode()).hexdigest(),native_template_sha256=hashlib.sha256(NATIVE.read_bytes()).hexdigest(),changed_scope='Only two scalar-type compile-time metadata declarations; original write_result cast/shuffle/add expressions byte-identical',compile_executed=False,GPU_executed=False),indent=2)+'\n')
