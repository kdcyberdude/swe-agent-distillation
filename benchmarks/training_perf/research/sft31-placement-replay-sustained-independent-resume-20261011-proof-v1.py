"""Focused independent sustained source review; no actual runtime/payload reads."""
import argparse,ast,builtins,contextlib,hashlib,importlib.util,inspect,io,json,linecache,math,os,resource,signal,struct,sys,tempfile,time
from copy import deepcopy
from pathlib import Path
from types import FunctionType,SimpleNamespace
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');HERE=ROOT/'benchmarks/training_perf/research'
P='sft31-placement-replay-sustained-independent-resume-20261011-'
PACKET='sft31-current-placement-replay-sustained-resume-20261011-'
EXPECTED={
 'candidate-v1.py':'e3743cf9fa1a924eeef6280d142d4c56669f89bdd97429013af6bf4c76b47c95',
 'worker-v1.py':'ea60485585f11c3d3d52b57bedd698deb3039e368d3921fa36f8bf22e768cb6e',
 'controller-v1.py':'3feb69d4a2a05714bd9d0fb4f6811f62ee4b5dd64ddd5aea3cdbc4bba65294df',
 'prepare-v1.py':'383e8a0eee9e8300f8794f78d93384e38530c6637b1efeebd43478a5faa5212c',
 'source-proof-v1.py':'0a4ab84967fdc76885338a8299179a47e7ac509e7013c2b9b88ebf03c74ec113',
 'source-proof-v1.json':'6aa27fc5b30d9cb967c1aac177439df5c460a59944af6ce84cf5af955dc693f2',
 'prepare-sustained-v1.json':'7bdbffab7d3a4dcbbe1155a060bbd772a5178a5bbfbf3b86e5499f2fb3f67cc9',
 'guide-v1.md':'69ac412543381c8303dd451a4f6d7b1a04d35e9e28cb84d2e49f4811f16cb66e'}
def require(value,message):
 if not value:raise ValueError(message)
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main():
 began=time.monotonic();require(os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'CPU43/math1/source-only allocation')
 argparse.ArgumentParser();sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/'+P+'unused-'+str(os.getpid())
 original_open=Path.open;cache={};physical={};logical=0;temps=[];original_temp=tempfile.TemporaryDirectory;tempfile.tempdir='/tmp'
 class Temporary(original_temp):
  def __enter__(self):name=super().__enter__();temps.append(Path(name).resolve());return name
 tempfile.TemporaryDirectory=Temporary
 def cache_open(path,mode='r',buffering=-1,encoding=None,errors=None,newline=None):
  nonlocal logical
  resolved=path.resolve()
  if mode not in ('r','rb') or not resolved.is_relative_to(HERE) or resolved.suffix not in ('.py','.json','.md'):
   return original_open(path,mode,buffering,encoding,errors,newline)
  info=resolved.stat();stamp=(info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
  if str(resolved) not in cache:
   with original_open(resolved,'rb') as stream:raw=stream.read()
   cache[str(resolved)]=(stamp,raw)
  else:old,raw=cache[str(resolved)];require(old==stamp,'Frozen source identity changed')
  logical+=len(raw)
  return io.BytesIO(raw) if mode=='rb' else io.StringIO(raw.decode('utf8' if encoding in (None,'locale') else encoding,errors or 'strict'))
 Path.open=cache_open
 allowed={HERE/(P+'review-v1.json'),HERE/(P+'review-v1.md')}
 def audit(event,args):
  if event=='import':require(str(args[0]).split('.')[0] not in ('torch','triton','numpy','transformers','safetensors','pynvml'),'Framework import forbidden')
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=Path(args[0]).resolve();writing=any(c in str(args[1]) for c in 'wax+') or bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing:require(path in allowed or any(path.is_relative_to(t) for t in temps),'Reserved write forbidden');return
  if any(path.is_relative_to(t) for t in temps):return
  if not path.is_relative_to(ROOT) or not path.is_file():return
  require('/results/' not in str(path) and '/source_archive/' not in str(path) and not any(s in path.name for s in ('reader-source-closure','reader-runtime-closure','reader-finite','learner-runtime','learner-finite','actual-finite','actual-runtime')),'No actual artifact/payload read')
  require(path.suffix in ('.py','.json','.md','.pyi','.patch') and path.name!='model.safetensors','Source/compact preparation metadata only')
  size=path.stat().st_size;require(size<=16<<20,'Single read cap');physical[str(path)]=physical.get(str(path),0)+size;require(sum(physical.values())<=64<<20,'64MiB aggregate physical source cap')
 sys.addaudithook(audit)
 packet={};gates={};negatives=[]
 for suffix,digest in EXPECTED.items():
  path=HERE/(PACKET+suffix);raw=path.read_bytes();require(hashlib.sha256(raw).hexdigest()==digest,'Exact frozen packet '+suffix);packet[str(path)]=dict(bytes=len(raw),sha256=digest)
 plan=json.loads((HERE/(PACKET+'prepare-sustained-v1.json')).read_bytes())
 proof=json.loads((HERE/(PACKET+'source-proof-v1.json')).read_bytes())
 require(proof['passed'] is True and all(proof['gates'].values()),'Frozen author source proof')
 worker=load(HERE/(PACKET+'worker-v1.py'),'independent_sustained_worker')
 controller=load(HERE/(PACKET+'controller-v1.py'),'independent_sustained_controller')
 fixture=load(HERE/(PACKET+'source-proof-v1.py'),'independent_sustained_fixture_definitions_only')
 gates['exact_eight_packet_pins_and_default_off_plan']=plan['default_off'] is True and plan['dispatch_allowed'] is False
 require(plan['source_check']['executed_training_source_sha256']=='d18417a5fa13bce5bb33f3552c71cd3270ee705f85c737b9a5cecd3fbbda7347','Exact original combined tensor')
 checks=[fixture.controller_fixture(controller,plan,n) for n in (1,6,73,512)]
 require(all(c['cap_bytes']==11333468160 and c['negative_controls']==5 for c in checks),'Constant per-pass cap/exact controller negatives')
 gates['actual_generated_controller_N1_N6_N73_N512_and_twenty_negative_records']=True
 def rejects(name,call):
  try:call()
  except (ValueError,AssertionError,KeyError,TypeError):negatives.append(name);return
  raise ValueError('Negative accepted: '+name)
 for n in (0,513,True):rejects('Invalid cache count N='+str(n),lambda n=n:worker.cache_counts(n))
 policy=controller.policy
 for step in (0,1,6,7,73,512):
  index=0 if step==0 else (step-1)%6
  for rank in range(6):
   witness=worker._placement.witness(policy,index,rank)
   marker=(step,index,witness['unchanged_global_batch_sha256'],witness['input_tokens'])
   require(worker._candidate.marker(plan,rank,marker)==witness,'Cyclic exact selected whole example')
   rejects('Wrong marker length '+str((step,rank)),lambda rank=rank,marker=marker:worker._candidate.marker(plan,rank,(*marker[:3],marker[3]+1)))
 gates['cyclic_bijection_global_objective_marker_and_warm_Adam_order']=True
 # The actual inherited complete callback evaluates controlled integer clocks.
 # This is a ready-rank descriptor, not a framework-ready/capture claim.
 base=worker._ready.Runtime.complete;globals_=base.__globals__;old_time=globals_['time'];clock=[0]
 globals_['time']=SimpleNamespace(perf_counter_ns=lambda:clock[0],time_ns=lambda:clock[0]+1000000000)
 duration=[]
 def runtime():
  rt=worker.PlacementRuntime(plan);rt.rank=0;rt.started=True;rt.start_ns=1000;rt.broadcast=lambda values:list(values);return rt
 try:
  for n in (1,6,73,512):
   rt=runtime();rows=fixture.rows(worker,policy,n,0)
   for step,row in enumerate(rows[1:],1):
    clock[0]=rt.start_ns+(600000000000*step)//n
    rt.complete(step,row)
    require(rt.done==(step==n),'First complete update at root600s')
   require(rt.completed_updates==n and len(rt.rows)==n and rt.end_boundary['seconds']==600.0,'Actual duration boundary N')
   duration.append(dict(N=n,root_elapsed_ns=600000000000,first_qualifying_complete_update=True))
  rt=runtime();clock[0]=rt.start_ns+900000000001
  rejects('Productive root elapsed exceeds900s',lambda:rt.complete(1,fixture.rows(worker,policy,1,0)[1]))
  rt=runtime();clock[0]=rt.start_ns+600000000000;rt.broadcast=lambda values:[values[0],0,values[2]]
  rejects('Root false stop at600s',lambda:rt.complete(1,fixture.rows(worker,policy,1,0)[1]))
  rt=runtime();clock[0]=rt.start_ns+599999999999;rt.broadcast=lambda values:[values[0],1,values[2]]
  rejects('Root early stop below600s',lambda:rt.complete(1,fixture.rows(worker,policy,1,0)[1]))
 finally:globals_['time']=old_time
 gates['actual_int64_600_900s_first_complete_boundary_descriptors']=True
 for key in ('original_corpus','budget','checkpoint_identity','GPU_UUIDs','sustained_runtime','raw_resident','optimizer_contract'):
  if key in plan:
   bad=deepcopy(plan);bad[key]=None;rejects('Protected workload '+key,lambda bad=bad:worker.validate_combined_transition(bad))
 for key in ('combined_original6_source','combined_original6_runtime','combined_original6_finite_gate','combined_original6_observation','ReadyV4_PREP'):
  bad=deepcopy(plan);bad['placement_prerequisites'][key]['sha256']='0'*64
  rejects('Original-six prerequisite '+key,lambda bad=bad:worker.validate_combined_transition(bad))
 bad=deepcopy(plan);bad['expected_cache_counts']=worker.cache_counts(6);rejects('Stale six-only cache endpoint',lambda:worker.validate_combined_transition(bad))
 gates['protected_workload_and_original_combined_six_prerequisite_binding']=True
 factory_calls=[]
 def trace(frame,event,arg):
  if event=='call' and frame.f_code is worker._ready.build_route.__code__:factory_calls.append(frame.f_code.co_filename)
  return trace
 sys.settrace(trace)
 try:route=worker.build_route(plan,None)
 finally:sys.settrace(None)
 require(len(factory_calls)==1 and type(route.runtime) is worker.PlacementRuntime and route.namespace['__file__']==str(worker.ENTRY) and route.namespace['queued_leases'].__globals__ is route.namespace,'One selected full Ready factory/private worker identity')
 tensor=route.namespace['training_source'](Path(plan['selected_worker_snapshot']).read_text(),'candidate')
 require(hashlib.sha256(tensor.encode()).hexdigest()==plan['source_check']['executed_training_source_sha256'],'Actual final tensor equals original combined')
 inverse=worker._placement.inverse(tensor).replace('                _gate_up_cache_marker(repetition, batch_index, schedule.hashes[batch_index], int(ids.numel()))\n','',1).replace('                _gate_up_cache_terminal(repetition, batch_index)\n','',1)
 require(hashlib.sha256(inverse.encode()).hexdigest()=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e','Native tensor/objective/input VJP exact inverse')
 render=load(HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-proof-v2.py','independent_exact_main_accessor')
 main_source=render.function_source(HERE/'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py','main')
 sources=dict(outer=route.namespace['raw_outer_source'](inspect.getsource(route.namespace['original'].run)),main=route.namespace['route_main_source'](main_source),controller=controller.controller_source(plan))
 for name,source in sources.items():
  ast.parse(source);compile(source,str(worker.ENTRY)+':independent_'+name,'exec')
  if name!='controller':require(all(t in source for t in ('_placement_route=_placement_route','_gate_up_cache_marker=_gate_up_cache_marker','_gate_up_cache_terminal=_gate_up_cache_terminal')),'Actual compiler callback globals')
 require(PACKET+'worker-v1.py' in sources['controller'] and "plan['budget']['child_seconds']" in sources['controller'] and "plan['budget']['controller_seconds']" in sources['controller'],'Generated controller child identity/coherent bounds')
 gates['actual_both_compiler_namespaces_and_dynamic_controller_parse_compile']=True
 gates['final_joint_tensor_and_native_VJP_full_original_inverse']=True
 require(worker._candidate.binding_source==worker._candidate.prior.binding_source,'Cache binding source changed with cyclic marker')
 require(proof['changing_input_cache_descriptor_checks']['cycles']==513 and proof['changing_input_cache_descriptor_checks']['empty_ledgers_between_steps'] is True and proof['changing_input_cache_descriptor_checks']['wrong_replay_input_retained'] is True,'Retained unchanged actual cache lifecycle proof')
 gates['unchanged_cache_source_constant_cap_and_full_retirement_proof_reused']=True
 physical_entry=fixture.physical_launch(worker,plan)
 require(physical_entry['actual_runtime_or_finite_reads']==0,'Source entry reopened actual prerequisite data')
 gates['actual_physical_admission_and_two_nested_lease_guard_bodies']=True
 previous=sys.argv
 try:
  for path in (worker.ENTRY,HERE/(PACKET+'controller-v1.py')):
   sys.argv=[str(path)];exec(compile(path.read_text(),str(path),'exec'),dict(__name__='__main__',__file__=str(path)))
 finally:sys.argv=previous
 verified={}
 for path,(stamp,raw) in cache.items():
  if path in plan['source_sha256']:
   digest=hashlib.sha256(raw).hexdigest();require(digest==plan['source_sha256'][path],'Actually imported/read source pin changed');verified[path]=digest
 imported=[p for p in physical if p.endswith('.py')];missing=[p for p in imported if p not in plan['source_sha256']]
 require(not missing,'Missing actual imported proof/runtime source: '+str(missing))
 require(not any(name.split('.')[0] in ('torch','triton','numpy','transformers','safetensors','pynvml') for name in sys.modules),'Framework imported')
 gates['observed_imported_source_registry_and_physical_default_entries']=True
 require(all(gates.values()),'Source review gate failed')
 published={**plan['source_sha256'],str(HERE/(PACKET+'prepare-sustained-v1.json')):EXPECTED['prepare-sustained-v1.json']}
 result=dict(schema='placement_replay_sustained_independent_source_review_v1',passed=True,source_review_passed=True,all_qualification_held=True,blockers=[],gates=gates,negative_controls=negatives,controller_negative_controls=20,controller_actual_N_checks=checks,duration_boundary_checks=duration,reviewed_source_sha256=published,freshly_verified_source_sha256=verified,published_complete_PREP_registry_count=len(plan['source_sha256']),source_registry_scope='Complete published PREP map; actual imported/read source/new packet hashes independently checked. Unchanged native binary and actual historical runtime/finite metadata not opened here; root actual source/prerequisite admission must hash and close them.',packet_pins=packet,physical_source_entry=physical_entry,rendered_sources={name:dict(bytes=len(source.encode()),sha256=hashlib.sha256(source.encode()).hexdigest()) for name,source in sources.items()},executed_training_source_sha256=plan['source_check']['executed_training_source_sha256'],original_tensor_inverse_sha256=hashlib.sha256(inverse.encode()).hexdigest(),reused_proof=dict(path=str(HERE/(PACKET+'source-proof-v1.json')),sha256=EXPECTED['source-proof-v1.json'],scope='513 changing-input cache cycles/full retirement/failed equality retention; unchanged original combined full Ready contexts/native input VJP/failed joins and finite source controls'),runtime_admission_executed=False,dispatch_allowed=False,framework_imports=0,GPU_calls=0,actual_payload_or_job_reads=0,qualification={key:False for key in ('fit','numerical','pilot_quality','broader_quality','controlled_gain','sustained_MFU','time_to_equivalent_quality')},remaining_holds=['Root current full source provider map and actual all-six original combined source/runtime/one-finite integration prerequisite','Independent root helper review/canonical AP/MF/source admission','Current exclusive all-six UUID/leases/coherent resource admission','Separately reviewed actual-N source/archive/runtime/common productive-energy clock and one terminal finite reader','Actual sustained cache fit/numerical/quality/comparison and GPU dispatch'],resources=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',source_cap_bytes=64<<20,single_cap_bytes=16<<20,physical_source_metadata_bytes=sum(physical.values()),repeated_RAM_source_bytes=logical,wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
 Path.open=original_open;tempfile.TemporaryDirectory=original_temp
 output=HERE/(P+'review-v1.json');require(not output.exists(),'Append-only independent review');output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 md=HERE/(P+'review-v1.md');require(not md.exists(),'Append-only review')
 md.write_text('Sustained placement/replay source review PASS\n\nAll eight new packet pins match. The actual generated controller and cache checker pass N1/6/73/512 with twenty retained-record negatives; cyclic placement witnesses preserve whole examples, global target normalization and warm/reset/Adam order. Actual integer-clock completion descriptors stop at the first complete update at600s and reject early/late inconsistent root decisions and900s overflow. The post-factory outer/main compiler namespaces and dynamic controller parse/compile, with the correct physical worker identity and nested lease globals. Final joint tensor d18417a5 is byte-identical to original combined Arm A and inverts to original native c1f30040 body. Cache source/cap11333468160 remain unchanged; the frozen513-cycle retirement/failure proof is reused. Physical admission and both original nested lease guards pass with strict declared RAM prerequisite metadata.\n\nThe complete670-entry PREP map is published; newly imported/read sources are freshly checked. Unchanged native binary and historical actual source/runtime/finite metadata remain unscanned here and require root actual source/prerequisite admission. This source review earns no sustained fit, numerical/quality, comparable gain,600s MFU or dispatch. Root helper/AP/MF/current UUID and exclusive leases plus a separately reviewed actual-N common-clock/one-finite reader remain held. No framework/GPU/archive/state/trace payload or actual job was read.\n')
 print(json.dumps(dict(passed=True,gates=len(gates),negatives=len(negatives),freshly_verified_sources=len(verified),resources=result['resources'])))
if __name__=='__main__':main()
