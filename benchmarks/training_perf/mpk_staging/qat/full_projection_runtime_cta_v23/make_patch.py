"""ABI-stable verified CTA metadata in existing per-graph task_config slot."""
from pathlib import Path
import argparse,difflib,hashlib,json
BASE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v8/source')
def build(root,patch):
    changes={}
    def change(name,before,after):
        old=changes.get(name,(root/name).read_text())
        if old.count(before)!=1:raise ValueError('Exact sharedCTA patch anchor '+name)
        changes[name]=old.replace(before,after)
    anchor='    task_config[op]=std::make_tuple(4,params[7],TASK_GEMMA31B_NATIVE_CTA_PARTIALS,variant);'
    change('src/kernel/graph.cc',anchor,'''    // Host-only encoding in the existing per-op variant slot: tag bit30,
    // original virtualCTA bits16..24, actual shared code variant bits0..15.
    // register_mugraph decodes before constructing any FullTaskDesc.
    if(variant<0 || variant>=65536 || params[4]<0 || params[4]>=512)
      throw std::runtime_error("Original native CTA host metadata range");
    int packed_native_variant=static_cast<int>(0x40000000u | (uint32_t(params[4])<<16) | uint32_t(variant));
    task_config[op]=std::make_tuple(4,params[7],TASK_GEMMA31B_NATIVE_CTA_PARTIALS,packed_native_variant);''')
    change('src/kernel/task_register.cc','+std::to_string(p[3])+","+std::to_string(p[4])+","+std::to_string(p[2])+', '+std::to_string(p[3])+",task_desc->task_metadata.task_offset,"+std::to_string(p[2])+')
    anchor='''    std::vector<FullTaskDesc> tasks;
    tb::Graph const &bgraph = cur_op->bgraph;'''
    change('src/kernel/runtime.cc',anchor,'''    // Existing task_config owns this per-op word; no Graph layout/global
    // pointer map change. AnnotatedGraph forwards it without indexing it.
    int native_CTA=-1;
    if(task_type==TASK_GEMMA31B_NATIVE_CTA_PARTIALS) {
      uint32_t packed=static_cast<uint32_t>(variant_id);
      if((packed & 0xfe000000u)!=0x40000000u)
        throw std::runtime_error("Missing tagged original native CTA host metadata");
      native_CTA=static_cast<int>((packed>>16)&0x1ffu);
      variant_id=static_cast<int>(packed&0xffffu);
      auto const& variants=TaskRegister::get_instance()->all_task_variants;
      auto entry=variants.find(TASK_GEMMA31B_NATIVE_CTA_PARTIALS);
      if(entry==variants.end() || size_t(variant_id)>=entry->second.size())
        throw std::runtime_error("Invalid shared original native CTA code variant");
    }
    std::vector<FullTaskDesc> tasks;
    tb::Graph const &bgraph = cur_op->bgraph;''')
    before='''            // These primitive callbacks use compiled immutable parameters, not the metadata union.
            if(task_type==TASK_GEMMA31B_NATIVE_ORDERED_FP32 || task_type==TASK_GEMMA31B_NATIVE_CTA_PARTIALS || task_type==TASK_GEMMA31B_NATIVE_BF16_EPILOGUE)task.task_metadata.raw_payload=0;'''
    after='''            // Native CTA uses only the verified virtualCTA low int32 word.
            if(task_type==TASK_GEMMA31B_NATIVE_ORDERED_FP32 || task_type==TASK_GEMMA31B_NATIVE_CTA_PARTIALS || task_type==TASK_GEMMA31B_NATIVE_BF16_EPILOGUE)task.task_metadata.raw_payload=0;
            if(task_type==TASK_GEMMA31B_NATIVE_CTA_PARTIALS)task.task_metadata.task_offset=native_CTA;'''
    change('src/kernel/runtime.cc',before,after)
    text=''.join(''.join(difflib.unified_diff((root/n).read_text().splitlines(True),v.splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n,v in changes.items());patch.write_text(text)
    return dict(base=str(root),patch=str(patch),patch_sha256=hashlib.sha256(text.encode()).hexdigest(),base_source_sha256={str(root/n):hashlib.sha256((root/n).read_bytes()).hexdigest() for n in changes},new_source_sha256={n:hashlib.sha256(v.encode()).hexdigest() for n,v in changes.items()},changes=changes)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=BASE);p.add_argument('--patch',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);a=p.parse_args();x=build(a.root,a.patch);x.pop('changes');a.receipt.write_text(json.dumps(x,indent=2)+'\n')
