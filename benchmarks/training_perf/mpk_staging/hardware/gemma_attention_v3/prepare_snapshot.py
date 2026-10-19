from pathlib import Path
import shutil,difflib,subprocess,json,hashlib
HERE=Path(__file__).parent
BASE=Path('/alex/gemma_swe_artifacts/mirage_inference_20261015/mirage')
PREV=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_attention_v2/source')
OUT=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_attention_v3/source')
assert not OUT.exists(),'retain old snapshots; choose new version'
shutil.copytree(PREV,OUT)
p=OUT/'src/kernel/task_register.cc';s=p.read_text()
s=s.replace('// OriginalBF16 KV append', (HERE/'memory_guards.cc').read_text()+'\n// OriginalBF16 KV append',1)
s=s.replace('  auto storage=[](auto const& x){return x.base_guid ? x.base_guid : x.guid;};\n  require(storage(ops[3]->dtensor)!=storage(ops[4]->dtensor));\n  for (int i:{0,1,2}) for(int j:{3,4})\n    require(storage(ops[i]->dtensor)!=storage(ops[j]->dtensor));','  for(auto* op:ops) gemma4_span(op->dtensor);\n  gemma4_disjoint(ops[3]->dtensor,ops[4]->dtensor);\n  for (int i:{0,1,2}) for(int j:{3,4})\n    gemma4_disjoint(ops[i]->dtensor,ops[j]->dtensor);')
s=s.replace('    ops.push_back(static_cast<tb::TBInputOp*>(op));','    auto* input=static_cast<tb::TBInputOp*>(op);\n    if(input->output_tensors.size()!=1) throw std::runtime_error("Gemma4 exactly one task tensor required");\n    ops.push_back(input);')
# Both tasks execute once with no looping/range reinterpretation.
s=s.replace('  std::vector<tb::TBInputOp*> ops;','  if(bgraph.forloop_range!=1) throw std::runtime_error("Gemma4 no task forloop allowed");\n  std::vector<tb::TBInputOp*> ops;')
s=s.replace('  mirage::transpiler::CodeKeeper code;\n  code.e("gemma4_mpk::owner_store<$>(",d);','  for(int i=0;i<5;++i) {\n    require(ops[i]->forloop_dim==(i==2 ? 0:1));\n    auto const& task=ops[i]->output_tensors[0];\n    auto const& global=ops[i]->dtensor;\n    require(task.num_dims==global.num_dims);\n    for(int j=0;j<global.num_dims;++j) require(task.dim[j]==global.dim[j]);\n  }\n  mirage::transpiler::CodeKeeper code;\n  code.e("gemma4_mpk::owner_store<$>(",d);')
needle='  mirage::transpiler::CodeKeeper code;\n  code.e("gemma4_mpk::decode_attention<$,$>(",d,window);'
replacement='''  if(ops[3]->dtensor.stride[0]!=1) throw std::runtime_error("Gemma4 position stride rejected");
  for(int i=0;i<5;++i) {
    if(ops[i]->forloop_dim!=(i==3 ? 0:1)) throw std::runtime_error("Gemma4 task forloop dim rejected");
    auto const& task=ops[i]->output_tensors[0];
    auto const& global=ops[i]->dtensor;
    if(task.num_dims!=global.num_dims) throw std::runtime_error("Gemma4 task rank rejected");
    for(int j=0;j<global.num_dims;++j) {
      int expected=(i==0 || i==4) && j==0 ? 1:global.dim[j];
      if(task.dim[j]!=expected) throw std::runtime_error("Gemma4 task partition rejected");
    }
    gemma4_span(global);
  }
  for(int i=0;i<4;++i) gemma4_disjoint(ops[4]->dtensor,ops[i]->dtensor);
  gemma4_disjoint(ops[1]->dtensor,ops[2]->dtensor);
  for(int i=0;i<3;++i) gemma4_disjoint(ops[3]->dtensor,ops[i]->dtensor);
  mirage::transpiler::CodeKeeper code;
  code.e("gemma4_mpk::decode_attention<$,$>(",d,window);'''
assert s.count(needle)==1;s=s.replace(needle,replacement);p.write_text(s)
(OUT/'include/mirage/persistent_kernel/tasks/gemma4/gemma4_attention.cuh').write_bytes((HERE/'gemma4_attention.cuh').read_bytes())
p=OUT/'python/mirage/mpk/persistent_kernel.py';s=p.read_text()
helper='\n'.join('    '+x if x else '' for x in (HERE/'python_guards.py').read_text().splitlines())+'\n\n'
s=s.replace('    def gemma4_kv_store_layer(',helper+'    def gemma4_kv_store_layer(',1)
s=s.replace('        if keys.guid==values.guid or any(x.guid==y.guid for x in (key,value,position) for y in (keys,values)):\n            raise ValueError(\'owner source/cache storage must be disjoint\')','        for x in (key,value,position,keys,values): self._gemma4_byte_span(x)\n        self._gemma4_disjoint(keys,values)\n        for x in (key,value,position):\n            for y in (keys,values): self._gemma4_disjoint(x,y)')
s=s.replace('        if output.guid in (query.guid,keys.guid,values.guid,position.guid):\n            raise ValueError(\'attention output must be disjoint from original readonly inputs\')','        for x in (query,keys,values,position,output): self._gemma4_byte_span(x)\n        for x in (query,keys,values,position): self._gemma4_disjoint(output,x)\n        self._gemma4_disjoint(keys,values)\n        for x in (query,keys,values): self._gemma4_disjoint(position,x)')
p.write_text(s)
for base,name in [(PREV,'incremental_guards.patch'),(BASE,'combined_attention_owner_guards.patch')]:
 patch=[]
 for p in sorted(OUT.rglob('*')):
  if not p.is_file():continue
  rel=str(p.relative_to(OUT));old=base/rel;a=old.read_text().splitlines(True) if old.exists() else []
  patch.extend(difflib.unified_diff(a,p.read_text().splitlines(True),fromfile='a/'+rel if old.exists() else '/dev/null',tofile='b/'+rel))
 (HERE/name).write_text(''.join(patch))
r=subprocess.run(['git','-C',str(BASE),'apply','--check',str((HERE/'combined_attention_owner_guards.patch').resolve())],capture_output=True,text=True);assert r.returncode==0,r.stderr
pre=Path('benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/hardware/attention_v3')
(pre/'snapshot_manifest_v1.json').write_text(json.dumps({'snapshot':str(OUT),'files':{str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*') if p.is_file()}},indent=2)+'\n')
print('v3 isolated alias/position/geometry patches prepared; applycheck passes')
