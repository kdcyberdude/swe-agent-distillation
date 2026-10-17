"""Generate reviewable patch against immutable pinned working checkout; never apply."""
from pathlib import Path
import difflib,subprocess
HERE=Path(__file__).parent
BASE=Path('/alex/gemma_swe_artifacts/mirage_inference_20261015/mirage')
changes={
'include/mirage/persistent_kernel/runtime_header.h':('  TASK_IDENTITY = 121,','  TASK_IDENTITY = 121,\n  TASK_GEMMA4_ATTENTION = 124,'),
'include/mirage/kernel/task_register.h':('  int register_embedding_task(', '  int register_gemma4_attention_task(threadblock::Graph const &bgraph,\n                                     std::vector<int> const &params);\n  int register_embedding_task('),
'include/mirage/persistent_kernel/persistent_kernel.cuh':('#include "runtime_header.h"','#include "runtime_header.h"\n#include "tasks/gemma4/gemma4_attention.cuh"'),
'src/kernel/graph.cc':('  if (name == "embedding") {','  if (name == "gemma4_attention") {\n    int variant_id=task_register->register_gemma4_attention_task(customized->bgraph,params);\n    task_config[op]=std::make_tuple(4,1,TASK_GEMMA4_ATTENTION,variant_id);\n  } else if (name == "embedding") {'),
'src/kernel/task_register.cc':('int TaskRegister::register_rmsnorm_task(', (HERE/'registration.cc').read_text()+'\nint TaskRegister::register_rmsnorm_task('),
'src/kernel/runtime.cc':('  task_type_to_name[TASK_RMS_NORM] = "TASK_RMS_NORM";','  task_type_to_name[TASK_RMS_NORM] = "TASK_RMS_NORM";\n  task_type_to_name[TASK_GEMMA4_ATTENTION] = "TASK_GEMMA4_ATTENTION";'),
'python/mirage/mpk/persistent_kernel.py':('    def linear_layer(', '\n'.join('    '+x if x else '' for x in (HERE/'builder_method.py').read_text().splitlines())+'\n\n    def linear_layer('),
}
patch=[]
for name,(needle,repl) in changes.items():
 a=(BASE/name).read_text();assert a.count(needle)==1,(name,a.count(needle))
 n=a.replace(needle,repl)
 if name=='src/kernel/task_register.cc':n=n.replace('#include "mirage/kernel/task_register.h"','#include "mirage/kernel/task_register.h"\n#include <stdexcept>')
 patch.extend(difflib.unified_diff(a.splitlines(True),n.splitlines(True),fromfile='a/'+name,tofile='b/'+name))
header='include/mirage/persistent_kernel/tasks/gemma4/gemma4_attention.cuh'
patch.extend(difflib.unified_diff([],(HERE/'gemma4_attention.cuh').read_text().splitlines(True),fromfile='/dev/null',tofile='b/'+header))
p=HERE/'registration.patch';p.write_text(''.join(patch))
r=subprocess.run(['git','-C',str(BASE),'apply','--check',str(p.resolve())],capture_output=True,text=True)
assert r.returncode==0,r.stderr
print('Registration patch applies; no source mutation')
