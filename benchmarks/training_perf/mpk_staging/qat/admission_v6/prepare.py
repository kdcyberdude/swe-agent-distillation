"""Freeze new QAT operation-screen candidate after exact CPU evidence checks."""
from pathlib import Path
import hashlib,json,shutil,sys
HERE=Path(__file__).parent.resolve();ROOT=HERE.parents[4]
PRE=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');STAGE=ART/'mpk_staging_v4/source'
UUID='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67';IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def coverage(spec):
 checks=dict(spec['source_sha256'])
 for p,d in spec['source_sha256'].items():checks[str(Path(p).resolve())]=d
 for p,d in checks.items():
  target=Path(p);covered=False
  for row in spec['mounts']:
   src,dst=Path(row['source']),Path(row['target'])
   if target==dst:actual=src
   elif src.is_dir() and target.is_relative_to(dst):actual=src/target.relative_to(dst)
   else:continue
   if actual.is_file() and sha(actual)==d:covered=True;break
  if not covered:raise ValueError('Pinned QAT path absent inside container: '+p)
 return len(spec['source_sha256'])
def prepare(bundle,runroot,label):
 if bundle.exists() or runroot.exists():raise ValueError('Choose new immutable candidate/output')
 source=HERE.parent/'admission_v5';old=json.loads((PRE/'mpk_cpu/qat/admission_v5/handoff.json').read_text())['sha256']
 target=bundle/'qat/admission_v5';target.mkdir(parents=True)
 for name in ('screen.py','bind_graph.py','native_control.py'):
  if sha(source/name)!=old[str(source/name)]:raise ValueError('Sealed V5 source changed')
  shutil.copy2(source/name,target/name)
 shutil.copy2(HERE/'outer.py',bundle/'outer.py');(bundle/'runtime_factory_v1').mkdir()
 observer=ART/'e2b_mpk_screen_candidate_v4/runtime_factory_v1';observer_handoff=json.loads((PRE/'mpk_cpu/e2b_admission_v1/candidate_v4_GPU_handoff.json').read_text())
 if sha(observer/'factory.py')!=observer_handoff['raw_trace_observer']['private_factory_sha256']:raise ValueError('Private raw observer changed')
 for name in ('factory.py','__init__.py'):shutil.copy2(observer/name,bundle/'runtime_factory_v1'/name)
 resource=PRE/'mpk_cpu/qat/admission_v5/qat_worker_resource_audit_v1.json';image=PRE/'mpk_cpu/staging_v4_CPU_image_import_v1.json';res=json.loads(resource.read_text())
 tiny=ART/'mpk_cpu_qat_device_v2/tiny_original_inputs_v3';manifest=json.loads((tiny/'manifest.json').read_text());fp64=PRE/'mpk_cpu/qat/device_v2/tiny_original_FP64_audit_v3.json'
 if len(manifest['tiles'])!=2 or manifest['activation']['shape']!=[1,128] or manifest['activation']['dtype']!='BF16':raise ValueError('Exact original activation/two-tile metadata required')
 for tile in manifest['tiles']:
  if tile['files']['packed']['shape']!=[64,16] or tile['files']['packed']['dtype']!='I32' or tile['files']['scales']['shape']!=[64,4] or tile['files']['scales']['dtype']!='BF16':raise ValueError('Original CT packed INT4 and BF16 group32 scale layout required')
 records=[manifest['activation']]+[r for t in manifest['tiles'] for r in t['files'].values()]
 for r in records:
  p=tiny/r['path']
  if sha(p)!=r['sha256']:raise ValueError('Original tiny QAT input changed')
  size={'BF16':2,'I32':4}[r['dtype']]
  for dim in r['shape']:size*=dim
  if p.stat().st_size!=size:raise ValueError('Original tiny input capacity/metadata changed')
 sources=[p for p in bundle.rglob('*') if p.is_file()]+[p for p in (STAGE/'include').rglob('*') if p.is_file()]+[p for p in (STAGE/'python').rglob('*') if p.is_file() and (p.suffix in ('.py','.so'))]
 sources+=[STAGE/'src/kernel/runtime.cc',ART/'runtime_dependencies_v2/manifest.json',resource,image,tiny/'manifest.json',fp64]+[tiny/r['path'] for r in records]+[Path(p) for p in res['source_sha256']]
 depfile=ART/'mpk_qat_task126_compile_image_v6/qat_two_tiles_sm120.so.d';sources.append(depfile)
 for token in depfile.read_text().replace('\\\n',' ').split():
  p=Path(token)
  if p.is_file() and p.is_relative_to(STAGE):sources.append(p)
 sources=list(dict.fromkeys(sources));pins={str(p):sha(p) for p in sources}
 runtime={'schema':'mirage-b1-onepass/v1','mode':'onepass','role':'qat-two-tile','GPU_uuid':UUID,'queue_label':label,'num_workers':4,'num_local_schedulers':4,'num_remote_schedulers':0,'context_length':32768,'compaction_tokens':24576,'use_cutlass_kernel':False,'profiler_layout':'global-split-blocks/v1','profiler_events_per_block':64,'outputs':{'tile0':{'shape':[1,64],'dtype':'bfloat16'},'tile1':{'shape':[1,64],'dtype':'bfloat16'}},'mirage_python_path':str(STAGE/'python'),'dependency_manifest_path':str(ART/'runtime_dependencies_v2/manifest.json'),'stage_extension_path':str(STAGE/'python/mirage/core.cpython-312-x86_64-linux-gnu.so'),'image_id':IMAGE,'output_dir':str(runroot/'result'),'trace_name':str(runroot/'result/task126_trace'),'profiler_header_path':str(STAGE/'include/mirage/persistent_kernel/profiler.h'),'persistent_header_path':str(STAGE/'include/mirage/persistent_kernel/persistent_kernel.cuh'),'task_registry_header_path':str(STAGE/'include/mirage/persistent_kernel/runtime_header.h'),'source_sha256':pins}
 runtime_path=bundle/'runtime_spec.json';write(runtime_path,runtime)
 gate={'actual_stage4_image_import_passed':True,'original_QAT_two_tile_codegen_passed':True,'actual_QAT_worker_SM120_compile_passed':True,'actual_QAT_worker_resource_gate_passed':True,'stage_mutating':False,'runtime_spec_sha256':sha(runtime_path),'evidence_sha256':{str(p):sha(p) for p in [resource,image]+[Path(p) for p in res['source_sha256']]}}
 gatepath=bundle/'gate_receipt.json';write(gatepath,gate)
 spec={'frozen':True,'GPU_uuid':UUID,'queue_label':label,'image_id':IMAGE,'stage_root':str(STAGE),'runtime_spec_path':str(runtime_path),'runtime_spec_sha256':sha(runtime_path),'tiny_inputs':str(tiny),'FP64_audit':str(fp64),'runtime_factory_source':str(bundle/'runtime_factory_v1/factory.py'),'resources':{'GPUs':1,'CPU_cores':8,'RAM_bytes':17179869184,'timeout_seconds':300},'gate_receipt':str(gatepath),'resource_audit':str(resource),'image_import_audit':str(image),'run_root':str(runroot),'output_dir':str(runroot/'result'),'screen_path':str(target/'screen.py'),'container_name':'qat-task126-stage4-'+label[-2:],'python_paths':[str(bundle),str(target),str(STAGE/'python'),str(ART/'runtime_dependencies_v2/python_deps')],'source_sha256':pins|{str(runtime_path):sha(runtime_path),str(gatepath):sha(gatepath)}}
 mounts=[{'source':str(bundle),'target':str(bundle),'readonly':True},{'source':str(runroot),'target':str(runroot),'readonly':False},{'source':str(STAGE),'target':str(STAGE),'readonly':True},{'source':str(ART/'runtime_dependencies_v2'),'target':str(ART/'runtime_dependencies_v2'),'readonly':True},{'source':str(tiny),'target':str(tiny),'readonly':True}]
 for name in ('cutlass','json','z3'):
  p=(STAGE/'deps'/name).resolve();mounts.append({'source':str(p),'target':str(p),'readonly':True})
 spec['mounts']=mounts
 # Exact file mounts close every resource/compiler receipt path not contained
 # in the already bounded directory mounts. Never mount broad ART or repo.
 for p in spec['source_sha256']:
  path=Path(p)
  if not any(path==Path(m['target']) or (Path(m['source']).is_dir() and path.is_relative_to(Path(m['target']))) for m in mounts):mounts.append({'source':p,'target':p,'readonly':True})
 coverage(spec);spec_path=bundle/'screen_spec.json';write(spec_path,spec)
 sys.path.insert(0,str(bundle));from outer import command,validate
 validate(spec_path,sha(spec_path));write(bundle/'unadmitted_command.json',{'command':command(spec,spec_path,sha(spec_path)),'spec_sha256':sha(spec_path),'admitted':False})
 return spec_path
if __name__=='__main__':print(prepare(ART/'qat_task126_candidate_v6',ART/'qat_task126_screen_v6','adk-qat-original-task126-stage4-sm120-20261017-v6'))
