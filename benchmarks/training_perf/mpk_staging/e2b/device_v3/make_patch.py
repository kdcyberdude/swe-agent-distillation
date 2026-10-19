"""Generate reviewable patch only; never modify the Mirage checkout."""
from pathlib import Path
import difflib
import sys

root=Path(sys.argv[1]);here=Path(__file__).resolve().parent.parent/'device'
here3=Path(__file__).resolve().parent
changes={}
def change(path,old,new):
    before=changes.get(path,(root/path).read_text())
    if before.count(old)!=1:raise ValueError('ambiguous patch anchor: '+path)
    changes[path]=before.replace(old,new)
change('include/mirage/persistent_kernel/runtime_header.h','  TASK_IDENTITY = 121,','  TASK_IDENTITY = 121,\n  TASK_GEMMA4_RMSNORM = 122,\n  TASK_GEMMA4_ROPE = 123,')
change('include/mirage/persistent_kernel/tasks/ampere/task_header.cuh','#include "rmsnorm.cuh"','#include "rmsnorm.cuh"\n#include "gemma4_primitives.cuh"')
change('include/mirage/kernel/task_register.h','  int register_rmsnorm_task(', '  int register_gemma4_primitive_task(threadblock::Graph const &, std::vector<int> const &);\n  int register_rmsnorm_task(')
change('src/kernel/task_register.cc','#include "mirage/kernel/task_register.h"','#include "mirage/kernel/task_register.h"\n#include <stdexcept>')
change('src/kernel/task_register.cc','TaskRegister *TaskRegister::singleton = nullptr;', 'TaskRegister *TaskRegister::singleton = nullptr;\n\n'+(here/'register_gemma4.inc').read_text())
change('src/kernel/graph.cc','  } else if (name == "rmsnorm") {','  } else if (name == "gemma4_rmsnorm" || name == "gemma4_rope") {\n    int variant_id = task_register->register_gemma4_primitive_task(customized->bgraph, params);\n    int ni = name == "gemma4_rope" ? 3 : (params[0] == 0 ? 2 : 1);\n    task_config[op] = std::make_tuple(ni, 1, name == "gemma4_rope" ? TASK_GEMMA4_ROPE : TASK_GEMMA4_RMSNORM, variant_id);\n  } else if (name == "rmsnorm") {')
change('python/mirage/mpk/persistent_kernel.py','    def embed_layer(', (here/'python_methods.inc').read_text()+'\n    def embed_layer(')

change('include/mirage/persistent_kernel/runtime_header.h','  TASK_GEMMA4_ROPE = 123,','  TASK_GEMMA4_ROPE = 123,\n  TASK_GEMMA4_ELEMENTWISE = 125,')
change('include/mirage/persistent_kernel/tasks/ampere/task_header.cuh','#include "gemma4_primitives.cuh"','#include "gemma4_primitives.cuh"\n#include "gemma4_elementwise.cuh"')
change('include/mirage/kernel/task_register.h','  int register_gemma4_primitive_task(', '  int register_gemma4_elementwise_task(threadblock::Graph const &, std::vector<int> const &);\n  int register_gemma4_primitive_task(')
change('src/kernel/task_register.cc','TaskRegister *TaskRegister::singleton = nullptr;', 'TaskRegister *TaskRegister::singleton = nullptr;\n\n'+(here3/'register_elementwise.inc').read_text())
change('src/kernel/graph.cc','  } else if (name == "rmsnorm") {','  } else if (name == "gemma4_elementwise") {\n    int variant_id=task_register->register_gemma4_elementwise_task(customized->bgraph,params);\n    int mode=params[0];\n    int ni=(mode==0 || mode==1 || mode==7 || mode==9)?2:1;\n    task_config[op]=std::make_tuple(ni,1,TASK_GEMMA4_ELEMENTWISE,variant_id);\n  } else if (name == "rmsnorm") {')
change('python/mirage/mpk/persistent_kernel.py','    def embed_layer(', (here3/'python_elementwise.inc').read_text()+'\n'+(here3/'python_linear.inc').read_text()+'\n    def embed_layer(')
patch=''
for path,after in changes.items():
    before=(root/path).read_text()
    patch+=''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/'+path,tofile='b/'+path))
path='include/mirage/persistent_kernel/tasks/ampere/gemma4_primitives.cuh'
patch+=''.join(difflib.unified_diff([], (here/'gemma4_primitives.cuh').read_text().splitlines(True),fromfile='/dev/null',tofile='b/'+path))
path='include/mirage/persistent_kernel/tasks/ampere/gemma4_elementwise.cuh'
patch+=''.join(difflib.unified_diff([], (here3/'gemma4_elementwise.cuh').read_text().splitlines(True),fromfile='/dev/null',tofile='b/'+path))
(here3/'gemma4_decode_tasks_v3.patch').write_text(patch)
