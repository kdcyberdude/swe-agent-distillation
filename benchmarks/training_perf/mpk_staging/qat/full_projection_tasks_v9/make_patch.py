"""Emit reserved Task132 patch; never mutate a stage or prior candidate."""
import argparse,difflib,hashlib,json
from pathlib import Path
def build(root,output):
    here=Path(__file__).parent.resolve();changes={}
    def change(name,before,after):
        text=changes.get(name,(root/name).read_text())
        if text.count(before)!=1:raise ValueError('Ambiguous Task132 anchor: '+name)
        changes[name]=text.replace(before,after)
    change('include/mirage/persistent_kernel/runtime_header.h','  TASK_IDENTITY = 121,','  TASK_IDENTITY = 121,\n  TASK_GEMMA31B_NATIVE_ORDERED_FP32 = 132,')
    change('include/mirage/persistent_kernel/tasks/ampere/task_header.cuh','#include "rmsnorm.cuh"','#include "rmsnorm.cuh"\n#ifdef MPK_GEMMA31B_NATIVE_ORDERED_FP32\n#include "gemma31b_ordered_fp32.cuh"\n#endif')
    change('include/mirage/kernel/task_register.h','  int register_rmsnorm_task(','  int register_gemma31b_native_ordered_fp32_task(threadblock::Graph const &, std::vector<int> const &);\n  int register_rmsnorm_task(')
    change('src/kernel/task_register.cc','int TaskRegister::register_rmsnorm_task(', (here/'register_task.inc').read_text()+'\nint TaskRegister::register_rmsnorm_task(')
    change('src/kernel/graph.cc','  } else if (name == "rmsnorm") {','  } else if(name=="gemma31b.native-marlin-ordered-fp32/v1") {\n    int variant=task_register->register_gemma31b_native_ordered_fp32_task(customized->bgraph,params);\n    task_config[op]=std::make_tuple(1,1,TASK_GEMMA31B_NATIVE_ORDERED_FP32,variant);\n  } else if (name == "rmsnorm") {')
    change('src/kernel/runtime.cc','  task_type_to_name[TASK_IDENTITY] = "TASK_IDENTITY";','  task_type_to_name[TASK_IDENTITY] = "TASK_IDENTITY";\n  task_type_to_name[TASK_GEMMA31B_NATIVE_ORDERED_FP32] = "TASK_GEMMA31B_NATIVE_ORDERED_FP32";')
    change('python/mirage/mpk/persistent_kernel.py','    def embed_layer(', (here/'python_method.inc').read_text()+'\n    def embed_layer(')
    change('python/mirage/mpk/persistent_kernel.py','    return common_cmd + specific_cmd + flags','    if getattr(mpk,"_gemma31b_native_ordered_fp32",False):\n        flags=[f for f in flags if f not in ("-use_fast_math","--use_fast_math")]\n        flags.append("-DMPK_GEMMA31B_NATIVE_ORDERED_FP32")\n    return common_cmd + specific_cmd + flags')
    change('python/mirage/mpk/profiler_persistent.py','    121: "TASK_IDENTITY",','    121: "TASK_IDENTITY",\n    132: "TASK_GEMMA31B_NATIVE_ORDERED_FP32",')
    added={'include/mirage/persistent_kernel/tasks/ampere/gemma31b_ordered_fp32.cuh':(here/'ordered_reduce.cuh').read_text()}
    def diff(a,b,x,y):return ''.join(line if line.endswith('\n') else line+'\n\\ No newline at end of file\n' for line in difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile=x,tofile=y))
    patch=''.join(diff((root/n).read_text(),s,'a/'+n,'b/'+n) for n,s in changes.items())+''.join(diff('',s,'/dev/null','b/'+n) for n,s in added.items());output.write_text(patch)
    return dict(patch=str(output),sha256=hashlib.sha256(patch.encode()).hexdigest(),source_sha256={str(root/n):hashlib.sha256((root/n).read_bytes()).hexdigest() for n in changes},modified_paths=list(changes),added_paths=list(added))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);a=p.parse_args();a.manifest.write_text(json.dumps(build(a.root,a.output),indent=2)+'\n')
