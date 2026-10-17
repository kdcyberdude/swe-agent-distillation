"""Create isolated task registration snapshot; never edit live Mirage sources."""
from pathlib import Path
import subprocess,shutil,json,hashlib,difflib
HERE=Path(__file__).parent
BASE=Path('/alex/gemma_swe_artifacts/mirage_inference_20261015/mirage')
OUT=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_attention_v2/source')
assert not OUT.exists(),'retain existing snapshot; choose new version'
patch=HERE.parent/'gemma_attention/registration.patch'
for line in patch.read_text().splitlines():
 if line.startswith('--- a/'):
  rel=line[len('--- a/'):];dest=OUT/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(BASE/rel,dest)
r=subprocess.run(['git','apply','--unsafe-paths',str(patch.resolve())],cwd=OUT,capture_output=True,text=True);assert r.returncode==0,r.stderr
changes={
'include/mirage/persistent_kernel/runtime_header.h':('  TASK_GEMMA4_ATTENTION = 124,','  TASK_GEMMA4_ATTENTION = 124,\n  TASK_GEMMA4_KV_OWNER = 127,'),
'include/mirage/kernel/task_register.h':('  int register_embedding_task(', '  int register_gemma4_owner_task(threadblock::Graph const &bgraph,\n                                std::vector<int> const &params);\n  int register_embedding_task('),
'src/kernel/graph.cc':('  if (name == "gemma4_attention") {','  if (name == "gemma4_kv_store") {\n    int variant_id=task_register->register_gemma4_owner_task(customized->bgraph,params);\n    task_config[op]=std::make_tuple(3,2,TASK_GEMMA4_KV_OWNER,variant_id);\n  } else if (name == "gemma4_attention") {'),
'src/kernel/task_register.cc':('int TaskRegister::register_gemma4_attention_task(', (HERE/'owner_registration.cc').read_text()+'\nint TaskRegister::register_gemma4_attention_task('),
'src/kernel/runtime.cc':('  task_type_to_name[TASK_GEMMA4_ATTENTION] = "TASK_GEMMA4_ATTENTION";','  task_type_to_name[TASK_GEMMA4_ATTENTION] = "TASK_GEMMA4_ATTENTION";\n  task_type_to_name[TASK_GEMMA4_KV_OWNER] = "TASK_GEMMA4_KV_OWNER";'),
'python/mirage/mpk/persistent_kernel.py':('    def gemma4_attention_layer(', '\n'.join('    '+x if x else '' for x in (HERE/'owner_builder.py').read_text().splitlines())+'\n\n    def gemma4_attention_layer('),
}
newpatch=[]
for rel,(needle,repl) in changes.items():
 p=OUT/rel;a=p.read_text();assert a.count(needle)==1,(rel,a.count(needle));n=a.replace(needle,repl);p.write_text(n)
 newpatch.extend(difflib.unified_diff(a.splitlines(True),n.splitlines(True),fromfile='a/'+rel,tofile='b/'+rel))
(HERE/'owner127.patch').write_text(''.join(newpatch))
# Full combined patch applies directly to original pinned working files.
combined=[]
for p in sorted(OUT.rglob('*')):
 if not p.is_file():continue
 rel=str(p.relative_to(OUT));original=BASE/rel;a=original.read_text().splitlines(True) if original.exists() else []
 combined.extend(difflib.unified_diff(a,p.read_text().splitlines(True),fromfile='a/'+rel if original.exists() else '/dev/null',tofile='b/'+rel))
(HERE/'combined_attention_owner127.patch').write_text(''.join(combined))
r=subprocess.run(['git','-C',str(BASE),'apply','--check',str((HERE/'combined_attention_owner127.patch').resolve())],capture_output=True,text=True);assert r.returncode==0,r.stderr
manifest={'original_checkout':str(BASE),'base_attention_patch_sha256':hashlib.sha256(patch.read_bytes()).hexdigest(),'snapshot':str(OUT),'files':{str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.rglob('*')) if p.is_file()}}
pre=Path('benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/hardware/attention_v2')
(pre/'snapshot_manifest_v1.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Isolated snapshot and owner127 registration patch prepared')
