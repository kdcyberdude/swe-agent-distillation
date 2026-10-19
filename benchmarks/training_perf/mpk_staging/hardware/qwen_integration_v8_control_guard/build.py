"""Full guarded Task128+129 patch against sealed stage4; CPU source only."""
from pathlib import Path
import difflib,hashlib,json
HERE=Path(__file__).parent.resolve();V7=HERE.parent/'qwen_integration_v7';BASE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v4/source')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def build():
 inputs={};files={}
 for p in (V7/'patched').rglob('*'):
  if p.is_file():inputs[str(p)]=sha(p);files[str(p.relative_to(V7/'patched'))]=p.read_text()
 name='src/kernel/task_register.cc';text=files[name]
 anchor='  code.e("qwen_original_gdn_v6::GdnDecodeStrides strides{10240,6240,6240,6240,786432};");'
 assert text.count(anchor)==1
 text=text.replace(anchor,'  code.e("int validated_control[8];");\n  code.e("qwen_gdn_control_v8::guard<"+std::to_string(params[0])+">(static_cast<int const*>(task_desc->input_ptrs[5]),qwen_gdn_scratch,validated_control);");\n'+anchor)
 raw='static_cast<int const*>(task_desc->input_ptrs[5])+3,static_cast<int const*>(task_desc->input_ptrs[5]),static_cast<int const*>(task_desc->input_ptrs[5])+2,'
 assert text.count(raw)==1;text=text.replace(raw,'validated_control+3,validated_control,validated_control+2,');files[name]=text
 name='include/mirage/persistent_kernel/tasks/ampere/task_header.cuh';anchor='#ifdef MPK_QWEN_ORIGINAL_GDN_MTP5\n';assert files[name].count(anchor)==1;files[name]=files[name].replace(anchor,anchor+'#include "qwen_control_guard.cuh"\n')
 header=HERE/'qwen_control_guard.cuh';inputs[str(header)]=sha(header);files['include/mirage/persistent_kernel/tasks/ampere/qwen_control_guard.cuh']=header.read_text()
 patch='';bases={}
 for name,text in files.items():
  original=BASE/name;old=original.read_text() if original.exists() else ''
  if original.exists():bases[str(original)]=sha(original)
  out=HERE/'patched'/name;out.parent.mkdir(parents=True,exist_ok=True);out.write_text(text)
  lines=difflib.unified_diff(old.splitlines(True),text.splitlines(True),fromfile='a/'+name if original.exists() else '/dev/null',tofile='b/'+name)
  patch+=''.join(line if line.endswith('\n') else line+'\n\\ No newline at end of file\n' for line in lines)
 target=HERE/'combined_guarded_task128_129.patch';target.write_text(patch)
 result={'patch_sha256':sha(target),'input_sha256':inputs,'base_sha256':bases,'mode':'full against sealedstage4; do not stack on v7','GPU_calls':0,'compilation':False}
 (HERE/'manifest.json').write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':print(json.dumps(build(),indent=2))
