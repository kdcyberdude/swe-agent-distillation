"""Emit private Task129 review patch; never mutate pinned Mirage source."""
import argparse,difflib,hashlib,json
from pathlib import Path

def build(root,output):
    here=Path(__file__).parent.resolve();changes={}
    def change(name,before,after):
        text=changes.get(name,(root/name).read_text())
        if text.count(before)!=1:raise ValueError('Ambiguous Task129 patch anchor: '+name)
        changes[name]=text.replace(before,after)
    change('include/mirage/persistent_kernel/runtime_header.h','  TASK_IDENTITY = 121,','  TASK_IDENTITY = 121,\n  TASK_QWEN_ORIGINAL_GDN_MTP5 = 129,')
    change('include/mirage/persistent_kernel/tasks/ampere/task_header.cuh','#include "rmsnorm.cuh"','#include "rmsnorm.cuh"\n#ifdef MPK_QWEN_ORIGINAL_GDN_MTP5\n#include "qwen_original_gdn.cuh"\n#endif')
    change('include/mirage/kernel/task_register.h','  int register_rmsnorm_task(','  int register_qwen_original_gdn_mtp5_task(threadblock::Graph const &, std::vector<int> const &);\n  int register_rmsnorm_task(')
    change('src/kernel/task_register.cc','#include "mirage/kernel/task_register.h"','#include "mirage/kernel/task_register.h"\n#include <stdexcept>')
    change('src/kernel/task_register.cc','TaskRegister *TaskRegister::singleton = nullptr;','TaskRegister *TaskRegister::singleton = nullptr;\n\n'+(here/'register_task.inc').read_text())
    change('src/kernel/graph.cc','  } else if (name == "rmsnorm") {','  } else if (name == "qwen.original-gdn-fp32-mtp5/v1") {\n    int variant_id=task_register->register_qwen_original_gdn_mtp5_task(customized->bgraph,params);\n    task_config[op]=std::make_tuple(6,2,TASK_QWEN_ORIGINAL_GDN_MTP5,variant_id);\n  } else if (name == "rmsnorm") {')
    change('python/mirage/mpk/persistent_kernel.py','    def embed_layer(', (here/'python_method.inc').read_text()+'\n    def embed_layer(')
    change('python/mirage/mpk/persistent_kernel.py','    return common_cmd + specific_cmd + flags','    if getattr(mpk,"_qwen_original_gdn_mtp5",False):\n        flags=[f for f in flags if f not in ("-use_fast_math","--use_fast_math")]\n        flags.append("-DMPK_QWEN_ORIGINAL_GDN_MTP5")\n    return common_cmd + specific_cmd + flags')
    change('python/mirage/mpk/profiler_persistent.py','    121: "TASK_IDENTITY",','    121: "TASK_IDENTITY",\n    129: "TASK_QWEN_ORIGINAL_GDN_MTP5",')
    added={'include/mirage/persistent_kernel/tasks/ampere/qwen_original_gdn.cuh':(here.parent/'device_v6_gdn_scratch/original_gdn_scratch.cuh').read_text()}
    def diff(a,b,old,new):
        return ''.join(line if line.endswith('\n') else line+'\n\\ No newline at end of file\n' for line in difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile=old,tofile=new))
    patch=''.join(diff((root/name).read_text(),value,'a/'+name,'b/'+name) for name,value in changes.items())
    patch+=''.join(diff('',value,'/dev/null','b/'+name) for name,value in added.items());output.write_text(patch)
    return dict(patch=str(output),sha256=hashlib.sha256(patch.encode()).hexdigest(),source_sha256={str(root/name):hashlib.sha256((root/name).read_bytes()).hexdigest() for name in changes},modified_paths=list(changes),added_paths=list(added),scope='Task129 original FP32 post-conv GDN MTP5 task only; no host build/GPU launch/checkpoint or live source mutation')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);a=p.parse_args();a.manifest.write_text(json.dumps(build(a.root,a.output),indent=2)+'\n')
