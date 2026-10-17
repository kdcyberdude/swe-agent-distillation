"""Freeze actual CPU-ready sources/spec/command, never admit or run a GPU job."""
from pathlib import Path
import argparse,hashlib,json,shutil
HERE=Path(__file__).parent;ROOT=HERE.parents[3]
PRE=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
UUID='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')


def observe_factory_source(text):
 start=text.index('    def run_onepass(self):')
 end=text.index('\ndef make_runtime(',start)
 return text[:start]+(HERE/'raw_observer_method.txt').read_text()+'\n'+text[end:]

def correct_numerical_source(text):
 old="bundle.prepare_trace('e2b_actual_numerical_chain')"
 if text.count(old)!=1:raise ValueError('numerical trace correction no longer applies')
 text=text.replace(old,"bundle.prepare_trace(str(output.resolve()/'e2b_actual_numerical_chain'))")
 old_reference="ref=ref_staged if dispatch.endswith('forward_native') else ref_fused"
 if text.count(old_reference)!=1:raise ValueError('numerical reference correction no longer applies')
 return text.replace(old_reference,"if dispatch not in ('GeluAndMul.forward_native','GeluAndMul.forward_cuda'):raise ValueError('unverified native GELU dispatch: '+dispatch)\n        ref=ref_staged")

def validate_mount_coverage(spec):
 # Check actual container targets as well as resolved host sources. This never
 # creates mounts or starts Docker. Every pinned file must be readable at its
 # exact hashed path inside the proposed container.
 mounts=[(Path(spec['bundle']),Path(spec['bundle']))]
 for row in spec['readonly_mounts']:
  source=Path(row['source'] if isinstance(row,dict) else row).resolve()
  target=Path(row['target'] if isinstance(row,dict) else str(source))
  mounts.append((source,target))
 missing=[]
 checks=dict(spec['source_sha256'])
 for name,digest in spec['source_sha256'].items():checks[str(Path(name).resolve())]=digest
 for name,digest in checks.items():
  pinned=Path(name);covered=False
  for source,target in mounts:
   if pinned==target:actual=source
   elif source.is_dir() and pinned.is_relative_to(target):actual=source/pinned.relative_to(target)
   else:continue
   if actual.is_file() and sha(actual)==digest:covered=True;break
  if not covered:missing.append(name)
 if missing:raise ValueError('pinned files absent from proposed container mounts: '+repr(missing))
 return len(spec['source_sha256'])

def prepare(stage,bundle,output,queue_label,resource,image):
 if bundle.exists() or output.exists():raise ValueError('choose new immutable bundle/output paths')
 (bundle/'controller').mkdir(parents=True)
 for name in ['screen.py','gates.py']:shutil.copy2(HERE/name,bundle/'controller'/name)
 sealed=PRE/'mpk_cpu/e2b/integration_v4/sources_v1';manifest=json.loads((sealed.parent/'handoff_v1.json').read_text())['source_sha256']
 for name in ['cache_binding.py','driver.py','native_export.py','onepass.py','runtime_factory.py','reshape_runtime.py']:
  if sha(sealed/name)!=manifest[name]:raise ValueError('sealed E2B integration changed')
  shutil.copy2(sealed/name,bundle/name)
 numerical=PRE/'mpk_cpu/e2b/numerical_screen_v5/sources_v1'
 (bundle/'numerical').mkdir()
 numerical_sha={'capture.py':'bc20dcc3fc8a293449551ece0dd6d419deae47c1ca68f8f2fd59be41f8ac3228','screen.py':'cd9c14c052ad373063aee4f7bd9a80692efbe3e4a055520ca8be81f4e88a86d3','retained.py':'aed75384b6c6ae87940990ddf5e4dfcac06b0dbcfa7a5a8ae13005d45c52fdcc'}
 for name in ['capture.py','screen.py','retained.py']:
  if sha(numerical/name)!=numerical_sha[name]:raise ValueError('sealed numerical source changed')
  target=bundle/'numerical'/('numerical_screen.py' if name=='screen.py' else name);shutil.copy2(numerical/name,target)
  if name=='screen.py':
   target.write_text(correct_numerical_source(target.read_text()))
 write(bundle/'numerical/provenance.json',{'sealed_source_sha256':numerical_sha,'integration_changes':{'screen.py':'rename numerical_screen.py; resolve trace inside numerical output directory; known native/CUDA GELU always staged BF16, reject unknown dispatch'},'GPU_execution':False})
 for name in ['lowerer.py','decode_graph_v3.py']:shutil.copy2(HERE.parent/'e2b/device_v3'/name,bundle/name)
 shutil.copy2(HERE.parent/'vllm_adapter/bridge.py',bundle/'bridge.py')
 (bundle/'runtime_factory_v1').mkdir()
 for name in ['__init__.py','factory.py']:shutil.copy2(HERE.parent/'runtime_factory_v1'/name,bundle/'runtime_factory_v1'/name)
 factory_copy=bundle/'runtime_factory_v1/factory.py'
 factory_copy.write_text(observe_factory_source(factory_copy.read_text()))
 identity=ART/'e2b_native_state_control_v2/inputs/inference_e2b_native_identity.py';shutil.copy2(identity,bundle/identity.name)
 state_audit=json.loads((PRE/'e2b_native_state_control_closed_audit_v2.json').read_text());state=next(Path(x).resolve() for x,d in state_audit['source_sha256'].items() if x.endswith('/state/state.json'))
 reference=ART/'e2b_mpk_screen_preparation_v2/reference335.json';data=ART/'e2b_offline_batch85_v1/input_contract.json';model=json.loads(data.read_text())['config']['model']
 dep=ART/'runtime_dependencies_v2/manifest.json';extension=stage/'python/mirage/core.cpython-312-x86_64-linux-gnu.so'
 f={'schema':'mirage-b1-onepass/v1','mode':'onepass','role':'e2b-fullgraph','queue_label':queue_label,'GPU_uuid':UUID,'image_id':IMAGE,'context_length':32768,'compaction_tokens':24576,'num_workers':64,'num_local_schedulers':4,'num_remote_schedulers':0,'output_dir':str(output/'mpk'),'trace_name':str(output/'mpk/trace'),'use_cutlass_kernel':True,'profiler_layout':'global-split-blocks/v1','profiler_events_per_block':8191,'outputs':{'logits_softcap':{'shape':[1,262144],'dtype':'bfloat16'}},'mirage_python_path':str(stage/'python'),'stage_extension_path':str(extension),'dependency_manifest_path':str(dep),'profiler_header_path':str(stage/'include/mirage/persistent_kernel/profiler.h'),'persistent_header_path':str(stage/'include/mirage/persistent_kernel/persistent_kernel.cuh'),'task_registry_header_path':str(stage/'include/mirage/persistent_kernel/runtime_header.h')}
 sources=[p for p in bundle.rglob('*') if p.is_file()]+[extension,dep]+[stage/'python/mirage'/x for x in ['__init__.py','mpk/persistent_kernel.py','mpk/profiler_persistent.py','mpk/kv_planner.py']]+[Path(f[x]) for x in ['profiler_header_path','persistent_header_path','task_registry_header_path']]
 sources.append(stage/'src/kernel/runtime.cc')
 sources+=list((stage/'python/mirage/lib').glob('*.so'))
 sources+=[p for p in (stage/'include').rglob('*') if p.is_file()]
 sources+=[p for p in (stage/'python/mirage').rglob('*.py') if p.is_file()]
 # Reuse actual compiler dependency provenance for CUTLASS/JSON surfaces.
 for depfile in stage.parent.rglob('*.so.d'):
  sources.append(depfile)
  for token in depfile.read_text().replace('\\\n',' ').split():
   q=Path(token)
   if q.is_file() and q.is_relative_to(stage):sources.append(q)
 sources=list(dict.fromkeys(sources))
 f['source_sha256']={str(p):sha(p) for p in sources};factory_path=bundle/'factory_spec.json';write(factory_path,f)
 numerical_factory=json.loads(json.dumps(f));numerical_factory['output_dir']=str(output/'numerical');numerical_factory['trace_name']=str(output/'numerical/trace')
 numerical_factory_path=bundle/'numerical_factory_spec.json';write(numerical_factory_path,numerical_factory)
 cache=ART/'e2b_closed_native_compile_cache_v1'
 spec={'schema':'e2b-onepass-admission/v1','GPU_uuid':UUID,'image_id':IMAGE,'queue_label':queue_label,'bundle':str(bundle),'output_dir':str(output),'native_responses_max':9,'candidate_max_tokens':512,'docker_cpu_limit':8,'docker_memory_gib':32,'timeout_seconds':600,'early_speed':{'steps_without_trace_export':8,'max_slowdown':4.0},'required_outer_uuids':[UUID],'container_name':'e2b-mpk-'+queue_label[-20:],'python_paths':[str(bundle/'controller'),str(bundle/'numerical'),str(bundle),str(stage/'python'),str(ART/'runtime_dependencies_v2/python_deps')],'runtime_environment':{},'input_path':str(data),'reference_path':str(reference),'raw_state_path':str(state),'factory_spec_path':str(factory_path),'numerical_factory_spec_path':str(numerical_factory_path),'cache_seed':str(cache),'cache_manifest_path':str(cache/'manifest.json'),'resource_audit_path':str(resource),'image_import_audit_path':str(image)}
 dependency_roots=[(stage/'deps'/name).resolve(strict=True) for name in ('cutlass','json','z3')]
 # Explicit mounts resolve upstream's absolute dependency symlinks without exposing ART.
 import ast
 retained_tree=ast.parse((bundle/'numerical/retained.py').read_text())
 retained_base=Path(next(ast.literal_eval(n.value.args[0]) for n in retained_tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BASE' for t in n.targets)))
 retained_files=[retained_base/'report.json']+[retained_base/f'language_model.model.layers.{layer}.mlp.gate_up_proj.pt' for layer in (0,15)]
 resource_receipt=json.loads(resource.read_text());resource_sources=[Path(x) for x in resource_receipt['source_sha256']]
 compiler_receipts=[p for p in sources if p.name.endswith('.so.d')]
 readonly=dependency_roots+retained_files+resource_sources+compiler_receipts+[stage,ART/'runtime_dependencies_v2',data,reference,state,cache/'manifest.json',resource,image]
 spec['readonly_mounts']=[str(p) for p in readonly]+[{'source':str(Path(model).resolve()),'target':model}]
 # Code/input/source hashes are checked before actual native startup; pending
 # resource audit intentionally prevents preparation of a launchable spec.
 pins=dict(f['source_sha256'])
 for p in [data,reference,state,factory_path,numerical_factory_path,cache/'manifest.json',resource,image]+retained_files+resource_sources:pins[str(p)]=sha(p)
 spec['source_sha256']=pins
 validate_mount_coverage(spec)
 path=bundle/'screen_spec.json';write(path,spec)
 import sys
 sys.path.insert(0,str(bundle/'controller'));from screen import build_command
 command=build_command(spec,path,sha(path));write(bundle/'unadmitted_command.json',{'command':command,'spec_sha256':sha(path),'admitted':False,'required_marker':'ADK_MPK_ADMITTED='+queue_label,'CPU_only_preparation':True})
 return {'bundle':str(bundle),'spec':str(path),'spec_sha256':sha(path),'factory_spec_sha256':sha(factory_path),'admitted':False,'command':command}

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--queue-label',required=True);p.add_argument('--resource-audit',type=Path,required=True);p.add_argument('--image-import-audit',type=Path,required=True);a=p.parse_args();print(json.dumps(prepare(a.stage.resolve(),a.bundle.resolve(),a.output.resolve(),a.queue_label,a.resource_audit.resolve(),a.image_import_audit.resolve()),indent=2))
