"""Isolated source patch only, based on sealed stage5. Never edits the stage."""
import difflib,hashlib,json
from pathlib import Path
HERE=Path(__file__).parent
STAGE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v5/source')
def patch():
    changes={};pins={}
    def edit(relative,old,new):
        path=STAGE/relative;text=changes.get(relative,path.read_text())
        if text.count(old)!=1:raise ValueError('source anchor changed: '+relative)
        pins[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();changes[relative]=text.replace(old,new)
    edit('include/mirage/kernel/task_register.h','  static TaskRegister *get_instance();','  static TaskRegister *get_instance();\n  int register_gemma31b_attention_task(threadblock::Graph const&,std::vector<int> const&);')
    edit('include/mirage/persistent_kernel/runtime_header.h','  // Hopper Tasks','  TASK_GEMMA31B_MULTI_KV_STORE = 135,\n  TASK_GEMMA31B_GQA_ATTENTION = 136,\n  // Hopper Tasks')
    edit('include/mirage/persistent_kernel/persistent_kernel.cuh','#include "runtime_header.h"','#include "runtime_header.h"\n#include "tasks/gemma31b/gemma31b_attention.cuh"')
    edit('src/kernel/task_register.cc','int TaskRegister::register_rmsnorm_task(', (HERE/'register.inc').read_text()+'\nint TaskRegister::register_rmsnorm_task(')
    edit('src/kernel/graph.cc','  if (name == "gemma4_kv_store") {','  if (name == "gemma31b_multi_kv_store" || name == "gemma31b_gqa_attention") {\n    int variant=task_register->register_gemma31b_attention_task(customized->bgraph,params);\n    bool owner=name=="gemma31b_multi_kv_store";\n    task_config[op]=std::make_tuple(owner?3:4,owner?2:1,owner?TASK_GEMMA31B_MULTI_KV_STORE:TASK_GEMMA31B_GQA_ATTENTION,variant);\n  } else if (name == "gemma4_kv_store") {')
    edit('src/kernel/runtime.cc','                task_type == TASK_SAMPLING_PARTIAL_SM100) {','                task_type == TASK_SAMPLING_PARTIAL_SM100 ||\n                task_type == TASK_GEMMA31B_MULTI_KV_STORE || task_type == TASK_GEMMA31B_GQA_ATTENTION) {')
    edit('src/kernel/runtime.cc','  task_type_to_name[TASK_RMS_NORM] = "TASK_RMS_NORM";','  task_type_to_name[TASK_RMS_NORM] = "TASK_RMS_NORM";\n  task_type_to_name[TASK_GEMMA31B_MULTI_KV_STORE] = "TASK_GEMMA31B_MULTI_KV_STORE";\n  task_type_to_name[TASK_GEMMA31B_GQA_ATTENTION] = "TASK_GEMMA31B_GQA_ATTENTION";')
    edit('python/mirage/mpk/persistent_kernel.py','    def finalize(self):',(HERE/'python.inc').read_text()+'\n    def finalize(self):')
    relative='include/mirage/persistent_kernel/tasks/gemma31b/gemma31b_attention.cuh';changes[relative]=(HERE/'gemma31b_attention.cuh').read_text()
    chunks=[]
    for relative,new in changes.items():
        path=STAGE/relative;old=path.read_text() if path.exists() else ''
        chunks.extend(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+relative if path.exists() else '/dev/null',tofile='b/'+relative))
    return ''.join(chunks),pins
if __name__=='__main__':
    text,pins=patch();(HERE/'attention_ring135_136.patch').write_text(text);(HERE/'stage5_pins.json').write_text(json.dumps(pins,indent=2)+'\n')
