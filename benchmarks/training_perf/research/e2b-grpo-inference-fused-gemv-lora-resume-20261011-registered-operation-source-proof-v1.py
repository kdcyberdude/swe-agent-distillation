"""Focused registered-caller composition proof; existing arithmetic reused."""
import argparse,ast,builtins,copy,hashlib,importlib.util,json,math,os,random,resource,sys,time
from pathlib import Path
from types import ModuleType,SimpleNamespace
HERE=Path(__file__).resolve().parent
P='e2b-grpo-inference-fused-gemv-lora-resume-20261011-'
GRAPH='e2b-grpo-inference-graph-screen-resume-20261011-'
ROOT=HERE.parents[2]
V=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
def require(value,message):
 if not value:raise ValueError(message)
def main():
 began=time.monotonic();require(os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Exact source-only allocation')
 argparse.ArgumentParser();reads=0
 outputs={HERE/(P+n) for n in ('registered-operation-source-proof-v1.json','registered-operation-preparation-v1.json','registered-operation-guide-v1.md')}
 def audit(event,args):
  nonlocal reads
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=Path(args[0]).resolve();writing=any(c in str(args[1]) for c in 'wax+') or bool(args[2]&(os.O_WRONLY|os.O_RDWR))
  if writing:require(path in outputs,'Owned proof outputs only');return
  require(path.parent==HERE or str(path).startswith(str(V)+'/'),'No payload/framework import reads')
  size=path.stat().st_size;require(size<=2<<20,'Single source cap');reads+=size;require(reads<=32<<20,'Aggregate source cap')
 sys.addaudithook(audit)
 worker=HERE/(P+'registered-operation-worker-v1.py');raw=worker.read_bytes()
 namespace=dict(__name__='_registered_operation_source_proof',__file__=str(worker))
 exec(compile(raw,str(worker),'exec'),namespace);expanded=namespace['source']()
 graph=namespace['pinned_module'](HERE/(GRAPH+'worker-v1.py'),namespace['GRAPH_SHA']);original=graph.source()
 restored=expanded.replace(namespace['NEW_BINDING'],namespace['OLD_BINDING'])
 restored=restored.replace('   methods=registered_methods(punica,active,meta,args)',"   methods={'native':baseline,'candidate':modified}")
 restored=restored.replace("P='"+P+"'","P='"+GRAPH+"'").replace("P+'registered-operation-preparation-v1.json'","P+'preparation-v1.json'")
 restored=restored.replace('root_admitted_e2b_lora_expand_SM120_registered_Punica_graph_operation_v1','root_admitted_e2b_lora_expand_SM120_graph_operation_v1').replace('e2b_lora_expand_SM120_registered_Punica_graph_operation_screen_v1','e2b_lora_expand_SM120_graph_operation_screen_v1')
 restored=restored.replace("timing_scope='GPU reset+registered-op add via actual Punica body per captured pair; one host graph submission per 100 operations; not actor latency'","timing_scope='GPU reset+native add per captured pair; one host graph submission per 100 operations; not actor latency'")
 restored=restored.replace(" require(active['counts']['eligible_calls']>0 and active['counts']['native_fallback_calls']==0 and punica.lora_expand is active['replacement'] and active['library'] is binding._ACTIVE['library'],'Eligible actual caller path and retained Library required')\n",'')
 restored=restored.replace("cases=records,registered_operator=binding.NAMESPACE+'::'+binding.OP,registered_schema=active['schema'],registered_dispatch_counts=dict(active['counts']),registered_counter_scope=active['counter_scope'],Library_retained_until_process_exit=True,actual_installed_Punica_add_expand_body=True,full_Punica_constructor_exercised=False,actor_loaded=False,wall_seconds=","cases=records,wall_seconds=")
 require(restored==original,'Whole frozen graph/reference/order/reset/timing/resource inverse')
 ast.parse(expanded);compile(expanded,str(worker),'exec')
 # Reuse only the frozen installed AST collaborator constructors, before its
 # six-case/fallback loops. No repeated generic or numerical fixture suite.
 fixture_path=HERE/(P+'expand-binding-source-proof-v1.py');fixture_raw=fixture_path.read_bytes()
 require(hashlib.sha256(fixture_raw).hexdigest()=='766953eb5f1aeb5a6b063d812bd0aad2631ccb6da2e2a500992a66b65c901cb2','Frozen collaborator changed')
 fn=next(n for n in ast.parse(fixture_raw).body if isinstance(n,ast.FunctionDef) and n.name=='main')
 begin=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='binding_path' for t in n.targets))
 end=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.For) and isinstance(n.iter,ast.Attribute) and n.iter.attr=='CASES')
 body=ast.parse('reads=0').body+fn.body[begin:end]+[ast.Return(value=ast.Call(func=ast.Name(id='locals',ctx=ast.Load()),args=[],keywords=[]))]
 fixture=ast.FunctionDef(name='fixture',args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[]),body=body,decorator_list=[])
 ns=dict(ast=ast,hashlib=hashlib,math=math,sys=sys,ModuleType=ModuleType,SimpleNamespace=SimpleNamespace,HERE=HERE,P=P,V=V,require=require)
 exec(compile(ast.fix_missing_locations(ast.Module(body=[fixture],type_ignores=[])),str(fixture_path),'exec'),ns)
 f=ns['fixture']();punica=f['punica'];active=f['active'];kernel=f['kernel'];original_op=f['original'];records=[]
 for widths in f['binding'].CASES:
  for dtype in ('FP32','BF16'):
   x,weights,out,meta=f['operands'](widths,dtype);actual_meta=SimpleNamespace(meta_args=lambda *a:tuple(meta));args=tuple(meta)
   methods=namespace['registered_methods'](punica,active,actual_meta,args)
   methods['native'](x,weights,out,*args,offset_start=0,add_inputs=True);before=kernel.calls[-1]
   methods['candidate'](x,weights,out,*args,offset_start=0,add_inputs=True);after=kernel.calls[-1]
   changed=[i for i,(a,b) in enumerate(zip(before[1],after[1])) if a!=b]
   require(changed==[f['bm_index']] and before[1][f['bm_index']]==64 and after[1][f['bm_index']]==16 and before[0]==after[0] and before[2]==after[2],'Actual installed caller→registered operator changes BM only')
   require(methods['candidate'].__code__.co_filename==str(worker),'Actual owned caller wrapper required')
   records.append(dict(widths=list(widths),dtype=dtype,registered_native_and_private_op=True,actual_Punica_body=True))
 require(active['counts']==dict(eligible_calls=6,native_fallback_calls=0) and original_op.calls==6,'Each arm reaches its exact registered implementation')
 negatives=[]
 def rejects(name,fn):
  try:fn()
  except (ValueError,AssertionError):negatives.append(name);return
  raise ValueError('Negative accepted: '+name)
 calls=len(kernel.calls);rejects('Metadata identity changed before kernel',lambda:methods['candidate'](x,weights,out,*tuple(reversed(args)),offset_start=0,add_inputs=True));require(len(kernel.calls)==calls,'Rejected metadata issued kernel')
 saved=punica.lora_expand;punica.lora_expand=original_op
 rejects('Caller global lost private registered op',lambda:namespace['registered_methods'](punica,active,actual_meta,args));punica.lora_expand=saved
 require(active['library'] is f['libraries'][0] and f['binding']._ACTIVE is active and f['binding'].install() is None and punica.lora_expand is saved,'Immutable Library and disabled-after-install retention')
 oldprep=json.loads((HERE/(GRAPH+'preparation-v1.json')).read_bytes())
 source_map=dict(oldprep['source_sha256'])
 for path in (worker,HERE/(P+'expand-binding-v1.py'),V/'utils/torch_utils.py'):
  source_map[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
 for path,digest in source_map.items():require(hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,'Current affected source changed: '+path)
 preparation=copy.deepcopy(oldprep);preparation.update(schema='held_e2b_registered_Punica_expand_graph_operation_preparation_v1',source_sha256=source_map,operation_worker=str(worker),binding=str(HERE/(P+'expand-binding-v1.py')),root_admission_schema='root_admitted_e2b_lora_expand_SM120_registered_Punica_graph_operation_v1',full_Punica_constructor_exercised=False,actor_loaded=False)
 preparation['future_command'][1]=str(worker)
 preparation['timing']['event_window']='One graph replay of 100 reset+registered expand pairs through actual installed Punica.add_expand body; GPU timings include identical reset, not Python/actor latency'
 preparation['remaining_holds']=['Independent source review and root source/backend/interpreter/device/lease/resource admission','Actual Torch dispatcher/CUDA graph integration and complete output/pointer/numerical/paired screen','Full Punica constructor/model runner compile/profile/actor capture and unchanged sampling/q/normalizer/RNG/commit witnesses','Genuine nonzero-variance learner/fullcycle, long-context capacity and numerical/pilot/broader quality']
 preparation['installed_source_scope']='Affected installed native kernel/metadata/Punica/registration sources pinned; interpreter binary and complete backend/package identity remain root-held'
 prerequisites={}
 for name in ('expand-binding-source-proof-v1.json','expand-binding-preparation-v1.json'):
  path=HERE/(P+name);data=path.read_bytes();prerequisites[str(path)]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
 for name in ('source-proof-v1.json','preparation-v1.json'):
  path=HERE/(GRAPH+name);data=path.read_bytes();prerequisites[str(path)]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
 preparation['inherited_prerequisites'].update(prerequisites)
 # Actual parser/run and complete prepared source guards, with bounded RAM
 # admission/preparation and allocation collaborators. Stop at first import.
 plan=dict(schema=preparation['root_admission_schema'],root_admitted=True,default_off=False,independent_source_review_passed=True,budget=namespace['BUDGET'],GPU_UUID=namespace['UUID'],cases=[list(c) for c in namespace['CASES']],source_sha256=copy.deepcopy(source_map),preparation_sha256=hashlib.sha256((json.dumps(preparation,indent=2,allow_nan=False)+'\n').encode()).hexdigest())
 actual_Path=namespace['Path'];prep_path=HERE/(P+'registered-operation-preparation-v1.json');admission=HERE/(P+'ROOT_ADMISSION_RAM_ONLY.json');output=HERE/(P+'ROOT_OUTPUT_RAM_ONLY.json')
 class ProofPath:
  def __init__(self,value):self.path=actual_Path(value)
  def __str__(self):return str(self.path)
  def __fspath__(self):return str(self.path)
  def __truediv__(self,name):return ProofPath(self.path/name)
  def is_absolute(self):return self.path.is_absolute()
  def is_file(self):return self.path==admission
  def stat(self):return SimpleNamespace(st_size=len(self.read_bytes()))
  def read_bytes(self):
   if self.path==admission:return json.dumps(plan).encode()
   if self.path==prep_path:return (json.dumps(preparation,indent=2,allow_nan=False)+'\n').encode()
   return self.path.read_bytes()
  def exists(self):return self.path!=output
  @property
  def parent(self):return SimpleNamespace(is_dir=lambda:self.path==output)
 class PreFrameworkStop(Exception):pass
 imports=[];real_import=builtins.__import__
 def importer(name,*args,**kwargs):
  if name=='torch':imports.append(name);raise PreFrameworkStop()
  return real_import(name,*args,**kwargs)
 saved_os=namespace['os'];saved_builtins=namespace['__builtins__'];saved_argv=sys.argv;saved_here=namespace['HERE']
 namespace['Path']=ProofPath;namespace['HERE']=ProofPath(HERE);namespace['os']=SimpleNamespace(environ=dict(CUDA_VISIBLE_DEVICES=namespace['UUID'],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1'),sched_getaffinity=lambda _:set(range(3)))
 namespace['__builtins__']={**vars(builtins),'__import__':importer}
 try:
  sys.argv=[str(worker),'--run','--plan',str(admission),'--output',str(output)]
  # Function builtins are captured on creation; compile the unchanged actual
  # run/main definitions in the exact private physical worker namespace.
  tree=ast.parse(expanded);functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('run','main')]
  exec(compile(ast.Module(body=functions,type_ignores=[]),str(worker),'exec'),namespace)
  try:namespace['main']()
  except PreFrameworkStop:pass
  else:raise ValueError('Admitted CLI did not reach exact pre-framework boundary')
  require(imports==['torch'],'Exactly one first framework import after all guards')
  for name,mutate in [('Wrong operation schema',lambda p:p.update(schema='unknown')),('Opt-in missing',lambda p:p.update(default_off=True)),('Missing source closure',lambda p:p['source_sha256'].pop(str(worker))),('Wrong UUID',lambda p:p.update(GPU_UUID='wrong'))]:
   before=len(imports);snapshot=copy.deepcopy(plan);mutate(plan);rejects(name,lambda:namespace['main']());require(len(imports)==before,'Rejected plan reached backend');plan.clear();plan.update(snapshot)
 finally:
  namespace['Path']=actual_Path;namespace['HERE']=saved_here;namespace['os']=saved_os;namespace['__builtins__']=saved_builtins;sys.argv=saved_argv
 # Execute the actual physical default entry after restoring all collaborators.
 saved_argv=sys.argv;sys.argv=[str(worker)]
 try:exec(compile(raw,str(worker),'exec'),dict(__name__='__main__',__file__=str(worker)))
 finally:sys.argv=saved_argv
 require(not any(n=='torch' or n.startswith('vllm') for n in sys.modules),'Framework imported')
 gates=dict(whole_frozen_graph_contract_inverse=True,source_parse_compile=True,actual_installed_Punica_body_both_arms=True,native_original_registered_operator_snapshot=True,all_six_eligible_descriptors_BM_only=True,exact_real_metadata_contract_and_pointer_guard_reused=True,private_Library_retained_until_process_exit=True,complete_prepared_affected_source_pins=True,actual_CLI_full_admission_before_first_framework_import=True,physical_default_entry_framework_free=True)
 receipt=dict(schema='e2b_registered_Punica_expand_graph_operation_source_proof_v1',passed=True,source_review_passed=True,source_only=True,gates=gates,negative_controls=negatives,blockers=[],descriptors=records,source_sha256=source_map,inherited_prerequisites=prerequisites,reused_graph_controls='Frozen graph PASS11/4: 100 resets/adds, no accumulation, reference/output/pointer checks and randomized batch events; unchanged whole inverse',reused_binding_controls='Frozen binding PASS11/13 native fallbacks/3 rejects; installed native schema/caller AST',framework_imports=0,GPU_calls=0,actual_artifact_reads=0,actual_registration_capture_or_numerical_test=False,full_Punica_constructor_exercised=False,actor_loaded=False,quality_qualified=False,performance_qualified=False,resources=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',physical_source_bytes=reads,wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
 for path,obj in ((HERE/(P+'registered-operation-source-proof-v1.json'),receipt),(prep_path,preparation)):
  require(not path.exists(),'Append-only owned receipt');path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
 guide=HERE/(P+'registered-operation-guide-v1.md');require(not guide.exists(),'Append-only guide')
 guide.write_text('Held actual registered-op/Punica graph screen\n\nThe control and candidate call the installed Punica.add_expand body with real LoRAKernelMeta. The control uses a private snapshot of that identical function and globals, changing only its lora_expand binding to the saved native registered operator. The candidate uses the actual Punica module global bound to the uniquely named private CUDA operator with the original schema/output mutation. The caller is created with only the two attributes add_expand consumes; the full constructor, model runner and actor are outside this operation screen.\n\nThe six shape/dtype cases, represented BF16 FP32 reference, tolerances, reset+100-add graph batches, stable pointers, eight warm replays, twelve seeded balanced paired windows, caps and sampling exclusions are exact frozen graph contracts. Counters describe Python eager/warm/capture calls, never graph replays. Library/operator/caller bindings remain alive and immutable until process exit; no uninstall or installed-file edit. Native registration has no fake implementation; compile/profile/actor graph compatibility is an actual runtime HOLD.\n\nRoot alone dispatches using preparation.future_command, benchmarks/.venv interpreter and exact SM120 GPU0 UUID. Limits are CPU3/RSS4GiB/reservedCUDA1GiB/wall180s/2MiB. The interpreter binary/full backend identity, independent review, root source/device/cost/leases, actual registration/capture/numerical/pointer/paired screen remain held. No actor/model/sampler/learner is loaded, no current recipe changes and no fullcycle or quality gain is earned. Energy is unmeasured; synthetic represented operands preserve production shapes, not production values.\n')
 print(json.dumps(dict(passed=True,gates=len(gates),negatives=len(negatives),resources=receipt['resources'])))
if __name__=='__main__':main()
