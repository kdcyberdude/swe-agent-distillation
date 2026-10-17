"""Conflict-resolved Task128/129 source preparation against sealed stage4 only."""
from pathlib import Path
import difflib,hashlib,json
HERE=Path(__file__).resolve().parent
ROOT=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v4/source')
QWEN=HERE.parents[1]/'qwen'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def build():
 changes={};inputs={}
 def read(p):inputs[str(p)]=sha(p);return p.read_text()
 def change(name,anchor,replacement):
  text=changes.get(name)
  if text is None:text=read(ROOT/name)
  if text.count(anchor)!=1:raise ValueError('ambiguous source anchor: '+name)
  changes[name]=text.replace(anchor,replacement)
 tasks=[('device_v7_fp8_registration','qwen_original_fp8_n64','TASK_QWEN_ORIGINAL_FP8_N64',128,'qwen.original-fp8-block128-n64/v1',4,1,'MPK_QWEN_ORIGINAL_FP8_N64','qwen_original_fp8.cuh'),('device_v8_gdn_registration','qwen_original_gdn_mtp5','TASK_QWEN_ORIGINAL_GDN_MTP5',129,'qwen.original-gdn-fp32-mtp5/v1',6,2,'MPK_QWEN_ORIGINAL_GDN_MTP5','qwen_original_gdn.cuh')]
 for directory,method,enum,number,key,ni,no,flag,header in tasks:
  source=QWEN/directory
  change('include/mirage/persistent_kernel/runtime_header.h','  // Hopper Tasks',f'  {enum} = {number},\n  // Hopper Tasks')
  change('include/mirage/persistent_kernel/tasks/ampere/task_header.cuh','#include "rmsnorm.cuh"',f'#include "rmsnorm.cuh"\n#ifdef {flag}\n#include "{header}"\n#endif')
  change('include/mirage/kernel/task_register.h','  int register_rmsnorm_task(',f'  int register_{method}_task(threadblock::Graph const &, std::vector<int> const &);\n  int register_rmsnorm_task(')
  change('src/kernel/task_register.cc','TaskRegister *TaskRegister::singleton = nullptr;','TaskRegister *TaskRegister::singleton = nullptr;\n\n'+read(source/'register_task.inc'))
  change('src/kernel/graph.cc','  } else if (name == "rmsnorm") {',f'  }} else if (name == "{key}") {{\n    int variant_id=task_register->register_{method}_task(customized->bgraph,params);\n    task_config[op]=std::make_tuple({ni},{no},{enum},variant_id);\n  }} else if (name == "rmsnorm") {{')
  change('python/mirage/mpk/persistent_kernel.py','    def embed_layer(',read(source/'python_method.inc')+'\n    def embed_layer(')
  change('python/mirage/mpk/persistent_kernel.py','    return common_cmd + specific_cmd + flags',f'    if getattr(mpk,"_{method}",False):\n        flags=[f for f in flags if f not in ("-use_fast_math","--use_fast_math")]\n        flags.append("-D{flag}")\n    return common_cmd + specific_cmd + flags')
  change('python/mirage/mpk/profiler_persistent.py','    150: "TASK_HOPPER_TASK_BEGIN",',f'    {number}: "{enum}",\n    150: "TASK_HOPPER_TASK_BEGIN",')
 # Stage4 already includes stdexcept. Do not duplicate or replace shared guards.
 assert '#include <stdexcept>' in changes['src/kernel/task_register.cc']
 added={'include/mirage/persistent_kernel/tasks/ampere/qwen_original_fp8.cuh':read(QWEN/'device_v5_fp8/qwen_original_fp8.cuh'),'include/mirage/persistent_kernel/tasks/ampere/qwen_original_gdn.cuh':read(QWEN/'device_v6_gdn_scratch/original_gdn_scratch.cuh')}
 patch='';modified={}
 for name,text in {**changes,**added}.items():
  out=HERE/'patched'/name;out.parent.mkdir(parents=True,exist_ok=True);out.write_text(text);modified[name]=sha(out)
  original=(ROOT/name).read_text() if name in changes else ''
  lines=difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile='a/'+name if name in changes else '/dev/null',tofile='b/'+name)
  patch+=''.join(line if line.endswith('\n') else line+'\n\\ No newline at end of file\n' for line in lines)
 target=HERE/'combined_task128_129.patch';target.write_text(patch)
 manifest={'base':str(ROOT),'input_sha256':inputs,'modified_sha256':modified,'patch_sha256':sha(target),'GPU_execution':False,'compilation':False}
 (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');return manifest
if __name__=='__main__':print(json.dumps(build(),indent=2))
