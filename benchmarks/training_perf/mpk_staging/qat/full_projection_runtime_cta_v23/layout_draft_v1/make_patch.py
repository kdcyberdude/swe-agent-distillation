"""Verified per-op native virtualCTA metadata, shared device code variants."""
from pathlib import Path
import argparse,difflib,hashlib,json
BASE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v8/source')
def build(root,patch):
    changes={}
    def change(name,before,after):
        old=changes.get(name,(root/name).read_text())
        if old.count(before)!=1:raise ValueError('Exact sharedCTA patch anchor '+name)
        changes[name]=old.replace(before,after)
    change('include/mirage/kernel/graph.h','      task_config;','      task_config;\n  // Filled only after native dispatch/operand validation in register_task.\n  std::unordered_map<mirage::kernel::KNOperator const *, int> native_CTA_task_offsets;')
    anchor='    task_config[op]=std::make_tuple(4,params[7],TASK_GEMMA31B_NATIVE_CTA_PARTIALS,variant);'
    change('src/kernel/graph.cc',anchor,anchor+'\n    native_CTA_task_offsets[op]=params[4];')
    change('src/kernel/task_register.cc','+std::to_string(p[3])+","+std::to_string(p[4])+","+std::to_string(p[2])+', '+std::to_string(p[3])+",task_desc->task_metadata.task_offset,"+std::to_string(p[2])+')
    before='''            // These primitive callbacks use compiled immutable parameters, not the metadata union.
            if(task_type==TASK_GEMMA31B_NATIVE_ORDERED_FP32 || task_type==TASK_GEMMA31B_NATIVE_CTA_PARTIALS || task_type==TASK_GEMMA31B_NATIVE_BF16_EPILOGUE)task.task_metadata.raw_payload=0;'''
    after='''            // Fixed primitive metadata starts clean; native CTA carries only
            // its host-validated original virtualCTA in the low int32 word.
            if(task_type==TASK_GEMMA31B_NATIVE_ORDERED_FP32 || task_type==TASK_GEMMA31B_NATIVE_CTA_PARTIALS || task_type==TASK_GEMMA31B_NATIVE_BF16_EPILOGUE)task.task_metadata.raw_payload=0;
            if(task_type==TASK_GEMMA31B_NATIVE_CTA_PARTIALS) {
              auto native=graph.native_CTA_task_offsets.find(cur_op);
              if(native==graph.native_CTA_task_offsets.end() || native->second<0 || native->second>=512)
                throw std::runtime_error("Missing verified original native virtualCTA metadata");
              task.task_metadata.task_offset=native->second;
            }'''
    change('src/kernel/runtime.cc',before,after)
    text=''.join(''.join(difflib.unified_diff((root/n).read_text().splitlines(True),v.splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n,v in changes.items());patch.write_text(text)
    return dict(base=str(root),patch=str(patch),patch_sha256=hashlib.sha256(text.encode()).hexdigest(),base_source_sha256={str(root/n):hashlib.sha256((root/n).read_bytes()).hexdigest() for n in changes},new_source_sha256={n:hashlib.sha256(v.encode()).hexdigest() for n,v in changes.items()},changes=changes)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=BASE);p.add_argument('--patch',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);a=p.parse_args();x=build(a.root,a.patch);x.pop('changes');a.receipt.write_text(json.dumps(x,indent=2)+'\n')
