"""Emit Task126 integration patch only; never modify a Mirage checkout."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path


def build(root,output):
    here=Path(__file__).resolve().parent;v2=here.parent/'device_v2'
    native=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_qat_device_v2/native_marlin')
    changes={}
    def change(name,old,new):
        raw=changes.get(name,(root/name).read_text())
        if raw.count(old)!=1:raise ValueError('Ambiguous private patch anchor: '+name)
        changes[name]=raw.replace(old,new)
    change('include/mirage/persistent_kernel/runtime_header.h','  TASK_IDENTITY = 121,','  TASK_IDENTITY = 121,\n  TASK_GEMMA31B_ORIGINAL_QAT_TILE = 126,')
    change('include/mirage/persistent_kernel/tasks/ampere/task_header.cuh','#include "rmsnorm.cuh"','#include "rmsnorm.cuh"\n#include "gemma31b_qat_tile.cuh"')
    change('include/mirage/kernel/task_register.h','  int register_rmsnorm_task(','  int register_gemma31b_original_qat_tile_task(threadblock::Graph const &, std::vector<int> const &);\n  int register_rmsnorm_task(')
    change('src/kernel/task_register.cc','#include "mirage/kernel/task_register.h"','#include "mirage/kernel/task_register.h"\n#include <stdexcept>')
    change('src/kernel/task_register.cc','TaskRegister *TaskRegister::singleton = nullptr;','TaskRegister *TaskRegister::singleton = nullptr;\n\n'+(here/'register_task.inc').read_text())
    change('src/kernel/graph.cc','  } else if (name == "rmsnorm") {','  } else if (name == "gemma31b_original_qat_group32_v1") {\n    int variant_id=task_register->register_gemma31b_original_qat_tile_task(customized->bgraph,params);\n    task_config[op]=std::make_tuple(3,1,TASK_GEMMA31B_ORIGINAL_QAT_TILE,variant_id);\n  } else if (name == "rmsnorm") {')
    change('python/mirage/mpk/persistent_kernel.py','    def embed_layer(', (here/'python_method.inc').read_text()+'\n    def embed_layer(')
    change('python/mirage/mpk/persistent_kernel.py','    return common_cmd + specific_cmd + flags',
        '    if getattr(mpk,"_gemma31b_original_qat_tile",False):\n        flags=[f for f in flags if f not in ("-use_fast_math","--use_fast_math")]\n        common_cmd.append("-I"+os.path.join(os.path.dirname(torch.__file__),"include"))\n    return common_cmd + specific_cmd + flags')
    change('python/mirage/mpk/profiler_persistent.py','    121: "TASK_IDENTITY",','    121: "TASK_IDENTITY",\n    126: "TASK_GEMMA31B_ORIGINAL_QAT_TILE",')
    added={'include/mirage/persistent_kernel/tasks/ampere/gemma31b_qat_tile.cuh':(v2/'qat_tile.cuh').read_text().replace('#include "marlin_mma.h"','#include "gemma31b_native/marlin_mma.h"')}
    for name in ['marlin.cuh','marlin_dtypes.cuh','marlin_mma.h','core/scalar_type.hpp']:
        added['include/mirage/persistent_kernel/tasks/ampere/gemma31b_native/'+name]=(native/name).read_text()
    patch=''
    def difference(before,after,fromfile,tofile):
        lines=difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile=fromfile,tofile=tofile)
        return ''.join(line if line.endswith('\n') else line+'\n\\ No newline at end of file\n' for line in lines)
    for name,raw in changes.items():
        patch+=difference((root/name).read_text(),raw,'a/'+name,'b/'+name)
    for name,raw in added.items():
        patch+=difference('',raw,'/dev/null','b/'+name)
    output.write_text(patch)
    return dict(patch=str(output),sha256=hashlib.sha256(patch.encode()).hexdigest(),modified_paths=list(changes),added_paths=list(added),
        source_sha256={str(root/name):hashlib.sha256((root/name).read_bytes()).hexdigest() for name in changes},
        scope='Reviewable private-stage patch only. No checkout/source mutated, host compiler or GPU execution. Native headers retain their upstream content; callback include path only is rebased.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    a=p.parse_args();a.manifest.write_text(json.dumps(build(a.root,a.output),indent=2)+'\n')
