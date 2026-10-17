"""Combined V9 Task132 + V11 Task133/134 patch against immutable stage5."""
import argparse,difflib,hashlib,importlib.util,json,shutil,subprocess,tempfile
from pathlib import Path
def build(root,output):
    here=Path(__file__).parent;vp=here.parent/'full_projection_tasks_v9/make_patch.py';sp=importlib.util.spec_from_file_location('qat_reducer_patch_v9',vp);v9=importlib.util.module_from_spec(sp);sp.loader.exec_module(v9)
    with tempfile.TemporaryDirectory(prefix='qat_v11_patch_') as tmp:
        tmp=Path(tmp);patch=tmp/'v9.patch';receipt=v9.build(root,patch)
        for rel in receipt['modified_paths']:
            target=tmp/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/rel,target)
        subprocess.run(['git','apply',str(patch)],cwd=tmp,check=True,capture_output=True)
        changes={rel:(tmp/rel).read_text() for rel in receipt['modified_paths']+receipt['added_paths']}
    def change(name,before,after):
        text=changes[name]
        if text.count(before)!=1:raise ValueError('Ambiguous V11 anchor '+name)
        changes[name]=text.replace(before,after)
    change('include/mirage/persistent_kernel/runtime_header.h','  TASK_GEMMA31B_NATIVE_ORDERED_FP32 = 132,','  TASK_GEMMA31B_NATIVE_ORDERED_FP32 = 132,\n  TASK_GEMMA31B_NATIVE_CTA_PARTIALS = 133,\n  TASK_GEMMA31B_NATIVE_BF16_EPILOGUE = 134,')
    change('include/mirage/persistent_kernel/tasks/ampere/task_header.cuh','#include "rmsnorm.cuh"','#include "rmsnorm.cuh"\n#ifdef MPK_GEMMA31B_NATIVE_PROJECTION\n#include "gemma31b_native_epilogue_v11.cuh"\n#endif')
    change('include/mirage/kernel/task_register.h','  int register_rmsnorm_task(','  int register_gemma31b_native_CTA_task(threadblock::Graph const &, std::vector<int> const &);\n  int register_gemma31b_native_BF16_epilogue_task(threadblock::Graph const &, std::vector<int> const &);\n  int register_rmsnorm_task(')
    change('src/kernel/task_register.cc','int TaskRegister::register_rmsnorm_task(', (here/'register.inc').read_text()+'\nint TaskRegister::register_rmsnorm_task(')
    change('src/kernel/graph.cc','  } else if (name == "rmsnorm") {','  } else if(name=="gemma31b.native-CTA-partials/v1") {\n    int variant=task_register->register_gemma31b_native_CTA_task(customized->bgraph,params);\n    task_config[op]=std::make_tuple(4,params[7],TASK_GEMMA31B_NATIVE_CTA_PARTIALS,variant);\n  } else if(name=="gemma31b.native-BF16-epilogue/v1") {\n    int variant=task_register->register_gemma31b_native_BF16_epilogue_task(customized->bgraph,params);\n    task_config[op]=std::make_tuple(1,1,TASK_GEMMA31B_NATIVE_BF16_EPILOGUE,variant);\n  } else if (name == "rmsnorm") {')
    change('src/kernel/runtime.cc','  task_type_to_name[TASK_IDENTITY] = "TASK_IDENTITY";','  task_type_to_name[TASK_IDENTITY] = "TASK_IDENTITY";\n  task_type_to_name[TASK_GEMMA31B_NATIVE_CTA_PARTIALS] = "TASK_GEMMA31B_NATIVE_CTA_PARTIALS";\n  task_type_to_name[TASK_GEMMA31B_NATIVE_BF16_EPILOGUE] = "TASK_GEMMA31B_NATIVE_BF16_EPILOGUE";')
    change('src/kernel/runtime.cc','            // Initialize input tensors to the task','            // These primitive callbacks use compiled immutable parameters, not the metadata union.\n            if(task_type==TASK_GEMMA31B_NATIVE_ORDERED_FP32 || task_type==TASK_GEMMA31B_NATIVE_CTA_PARTIALS || task_type==TASK_GEMMA31B_NATIVE_BF16_EPILOGUE)task.task_metadata.raw_payload=0;\n            // Initialize input tensors to the task')
    change('python/mirage/mpk/persistent_kernel.py','    def embed_layer(', (here/'methods.inc').read_text()+'\n    def embed_layer(')
    change('python/mirage/mpk/persistent_kernel.py','    return common_cmd + specific_cmd + flags','    if getattr(mpk,"_gemma31b_native_projection",False):\n        flags=[f for f in flags if f not in ("-use_fast_math","--use_fast_math")]\n        flags.extend(["-DMPK_GEMMA31B_NATIVE_PROJECTION","--expt-relaxed-constexpr"])\n        common_cmd.append("-I"+os.path.join(os.path.dirname(torch.__file__),"include"))\n    return common_cmd + specific_cmd + flags')
    change('python/mirage/mpk/profiler_persistent.py','    121: "TASK_IDENTITY",','    121: "TASK_IDENTITY",\n    133: "TASK_GEMMA31B_NATIVE_CTA_PARTIALS",\n    134: "TASK_GEMMA31B_NATIVE_BF16_EPILOGUE",')
    for name in ('gemma31b_native_cta_rows_v11.cuh','gemma31b_native_epilogue_v11.cuh'):
        text=(here/name).read_text()
        if name.startswith('gemma31b_native_cta'):
            for native in ('marlin.cuh','marlin_dtypes.cuh','dequant.h','marlin_mma.h','core/scalar_type.hpp'):text=text.replace('"'+native+'"','"gemma31b_native/'+native+'"')
        changes['include/mirage/persistent_kernel/tasks/ampere/'+name]=text
    native=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_qat_device_v2/native_marlin/dequant.h');changes['include/mirage/persistent_kernel/tasks/ampere/gemma31b_native/dequant.h']=native.read_text()
    def diff(old,new,a,b):return ''.join(line if line.endswith('\n') else line+'\n\\ No newline at end of file\n' for line in difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile=a,tofile=b))
    content='';pins={}
    for name,new in changes.items():
        old=(root/name).read_text() if (root/name).exists() else '';content+=diff(old,new,'a/'+name if old else '/dev/null','b/'+name)
        if old:pins[str(root/name)]=hashlib.sha256(old.encode()).hexdigest()
    output.write_text(content)
    return dict(patch=str(output),sha256=hashlib.sha256(content.encode()).hexdigest(),stage_source_sha256=pins,scope='Combined132/133/134 candidate, unapplied to immutable stage5')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);a=p.parse_args();a.manifest.write_text(json.dumps(build(a.root,a.output),indent=2)+'\n')
