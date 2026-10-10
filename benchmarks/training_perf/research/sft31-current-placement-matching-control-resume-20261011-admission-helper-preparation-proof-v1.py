"""Exact prepared matching-control helper/admission/manifest path in RAM only."""
import contextlib, hashlib, importlib.util, io, json, os, resource, sys, time, types
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='sft31-current-placement-matching-control-resume-20261011-'
OUTPUT=H/(P+'admission-helper-preparation-proof-v1.json')
HELPER=H/(P+'admission-helper-preparation-v1.py')
GUIDE=H/(P+'admission-helper-preparation-guide-v1.md')
def load(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def encoded(value):return (json.dumps(value,indent=2)+'\n').encode()
def ref(path):
 p=Path(path).resolve();b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def main():
 started=time.monotonic();assert os.sched_getaffinity(0)=={43} and os.environ['CUDA_VISIBLE_DEVICES']==''
 assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
 resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);resource.setrlimit(resource.RLIMIT_CPU,(59,59))
 sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/matching_helper_no_bytecode_'+str(os.getpid())
 reads={}
 def audit(event,args):
  if event=='import':assert str(args[0]).split('.')[0] not in ('torch','triton','numpy','transformers','safetensors','pynvml')
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  p=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
  writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing:assert p==OUTPUT,'Only owned proof receipt may be written';return
  if not p.is_relative_to(ROOT) or not p.exists():return
  assert '/results/' not in str(p) and '/source_archive/' not in str(p) and '.trace.json' not in p.name
  assert p.suffix in ('.py','.json','.md') and p.stat().st_size<=2<<20
  assert not any(s in p.name for s in ('learner-runtime','learner-finite','state-finite','runtime-reader-result','reader-result','finite-readout')),'No actual runtime/finite evidence reads'
  reads[str(p)]=reads.get(str(p),0)+p.stat().st_size;assert sum(reads.values())<=32<<20
 sys.addaudithook(audit)
 w=load(H/(P+'worker-v1.py'),'prepared_matching_control')
 queue=load(ROOT/'benchmarks/training_perf/gpu_queue.py','prepared_queue_schema_only')
 helper=load(HELPER,'prepared_matching_helper')
 prep_path=w.PREPS['integration'];prep_raw=prep_path.read_bytes();prep=json.loads(prep_raw)
 assert len(prep['source_sha256'])==609 and prep['default_off'] and not prep['dispatch_allowed']
 pristine_raw=w.pristine.AP.read_bytes();pristine=json.loads(pristine_raw)
 cb_path=H/(w.CB+'admitted-v1.json');cb_raw=cb_path.read_bytes();cb_plan=json.loads(cb_raw)
 mandatory=[str(p) for p in (w.ENTRY,H/(P+'controller-v1.py'),w.INSTALLER,w.CENTERED,H/(w.GF+'candidate-v1.py'),w.BINDING,w.OWNER,H/(w.TP+'worker-v3.py'),H/(w.TP+'installer-v1.py'),H/(w.TP+'candidate-v1.py'))]
 critical=[ref(p) for p in mandatory];assert all(prep['source_sha256'][r['path']]==r['sha256'] for r in critical)
 helper_pin=ref(HELPER);proof_pin=ref(Path(__file__));guide_pin=ref(GUIDE)
 published={**prep['source_sha256'],**{r['path']:r['sha256'] for r in (helper_pin,proof_pin,guide_pin)}}
 original=dict(read=w.read,write=w.write,sha=w.sha,load=w.load,pristine=w.pristine.admission,pinned=w.pristine.worker.base.pinned_record)
 historical={};quality=dict(numerical=False,pilot=False,broader=False)
 def prior(reference,value):historical[reference['path']]=(deepcopy(reference),deepcopy(value))
 mlp=prep['current_MLP_prerequisites'];combined=prep['combined_actual_prerequisites']
 prior(mlp['runtime'],dict(runtime_metadata_closure_passed=True,qualification=quality))
 prior(mlp['finite'],dict(passed=True,tensor_integrity_passed=True,gates=dict(finite=True),job_label=pristine['job_label'],actual_runtime_metadata_closure=mlp['runtime'],qualification=quality))
 prior(combined['runtime'],dict(combined_source_and_runtime_closure_passed=True,runtime_metadata_closure_passed=True,packing_fusion_fill_all6_passed=True,P2_runtime_order_all6_passed=True,qualification=quality))
 prior(combined['finite'],dict(tensor_integrity_passed=True,actual_productive_updates=1,qualification=quality))
 memory={};counters={};root_omit=None;ap_mutation=None
 def ram_read(path):
  p=str(Path(path).resolve())
  if p in memory:return json.loads(memory[p])
  if p in historical:return deepcopy(historical[p][1])
  return original['read'](path)
 def ram_sha(path):
  p=str(Path(path).resolve());counters['hash_calls']+=1
  if p in memory:return hashlib.sha256(memory[p]).hexdigest()
  if p in historical:return historical[p][0]['sha256']
  if p in published:return published[p]
  if p==str(w.pristine.AP):return hashlib.sha256(pristine_raw).hexdigest()
  if p==str(cb_path):return hashlib.sha256(cb_raw).hexdigest()
  return original['sha'](path)
 allowed={str(H/(P+n)) for n in ('root-source-review-v1.json','admitted-integration-v1.json','queue-manifest-integration-v1.json','root-actual-admission-v1.json')}
 def ram_write(path,value):
  p=str(Path(path).resolve());assert p in allowed
  if p.endswith('root-source-review-v1.json') and root_omit:value['reviewed_source_sha256'].pop(root_omit)
  if p.endswith('admitted-integration-v1.json') and ap_mutation:ap_mutation(value)
  memory[p]=encoded(value);counters['writes'].append(p)
 class RAMPath:
  def __init__(self,p):self.p=str(Path(p).resolve())
  def resolve(self):return self
  def stat(self):return types.SimpleNamespace(st_size=len(memory[self.p])) if self.p in memory else Path(self.p).stat()
  def __str__(self):return self.p
  def __fspath__(self):return self.p
 def cb_pinned(reference,label):
  assert reference['path'] in historical and reference==historical[reference['path']][0]
  counters['prerequisite_calls']+=1;return deepcopy(historical[reference['path']][1])
 def cb_admission(path):
  assert str(path)==str(cb_path);counters['ancestor_admission_calls']+=1;return deepcopy(cb_plan)
 CB=types.SimpleNamespace(AP=cb_path,admission=cb_admission,base=types.SimpleNamespace(pinned=cb_pinned))
 def worker_load(path,name):
  assert str(path)==str(H/(w.CB+'worker-v1.py')) and name=='untouched_actual_combined_admission';return CB
 def pristine_admission(path):
  assert str(path)==str(w.pristine.AP);counters['ancestor_admission_calls']+=1;return deepcopy(pristine)
 pinned=types.FunctionType(original['pinned'].__code__,{**original['pinned'].__globals__,'sha':ram_sha,'read':ram_read},original['pinned'].__name__,original['pinned'].__defaults__)
 validate=types.FunctionType(queue.validate.__code__,{**queue.validate.__globals__,'sha':ram_sha},queue.validate.__name__,queue.validate.__defaults__);validate.__kwdefaults__=queue.validate.__kwdefaults__
 def helper_load(path,name):
  if str(path)==str(w.ENTRY):return w
  assert str(path)==str(ROOT/'benchmarks/training_perf/gpu_queue.py');counters['manifest_calls']+=1;return types.SimpleNamespace(validate=validate)
 packet_path=H/(P+'independent-source-review-v1.json');independent_path=H/(P+'independent-root-admission-review-v1.json')
 def run(input_omit=None,emitted_omit=None,mutation=None,review_failure=None):
  nonlocal memory,counters,root_omit,ap_mutation
  counters=dict(hash_calls=0,ancestor_admission_calls=0,prerequisite_calls=0,manifest_calls=0,writes=[])
  memory={str(prep_path):prep_raw};root_omit=emitted_omit;ap_mutation=mutation
  packet=dict(source_review_passed=True,blockers=[],gates=dict(synthetic_review=True),reviewed_source_sha256=deepcopy(prep['source_sha256']))
  independent=dict(source_review_passed=True,blockers=[],gates=dict(synthetic_helper_review=True),reviewed_source_sha256=deepcopy(published))
  if input_omit:independent['reviewed_source_sha256'].pop(input_omit)
  if review_failure=='packet':packet['source_review_passed']=False
  if review_failure=='helper':independent['blockers']=['synthetic blocked review']
  memory[str(packet_path)],memory[str(independent_path)]=encoded(packet),encoded(independent)
  w.read,w.write,w.sha,w.load=ram_read,ram_write,ram_sha,worker_load;w.pristine.admission=pristine_admission;w.pristine.worker.base.pinned_record=pinned
  g={**vars(helper),'load':helper_load,'Path':RAMPath,'os':types.SimpleNamespace(sched_getaffinity=lambda _:{47},environ=os.environ),'resource':types.SimpleNamespace(RLIMIT_AS=resource.RLIMIT_AS,setrlimit=lambda *a:None),'signal':types.SimpleNamespace(SIGALRM=14,signal=lambda *a:None,alarm=lambda *a:None)}
  exact_main=types.FunctionType(helper.main.__code__,g,helper.main.__name__,helper.main.__defaults__)
  error=None
  try:
   with contextlib.redirect_stdout(io.StringIO()):exact_main()
  except Exception as e:error=dict(type=type(e).__name__,message=str(e))
  finally:
   w.read,w.write,w.sha,w.load=(original[k] for k in ('read','write','sha','load'));w.pristine.admission=original['pristine'];w.pristine.worker.base.pinned_record=original['pinned']
  return dict(error=error,counters=deepcopy(counters),records={p:json.loads(memory[p]) for p in counters['writes']})
 positive=run();assert positive['error'] is None,positive
 negatives=[]
 for path in mandatory:
  for stage in ('input','emitted'):
   r=run(**({'input_omit':path} if stage=='input' else {'emitted_omit':path}))
   assert r['error'] and r['counters']['manifest_calls']==0
   if stage=='input':assert not r['counters']['writes']
   negatives.append(dict(name=stage+'_mandatory_provider',provider=path,error=r['error'],MF_written=False))
 for name,mutation in [('extra_AP_source',lambda p:p['source_sha256'].update({str(HELPER):helper_pin['sha256']})),('matching_assignment',lambda p:p['root_binding']['matching_control'].update(assignment='placement')),('rank_UUID_order',lambda p:p['GPU_UUIDs'].reverse()),('original_corpus',lambda p:p['original_corpus']['batches'][0]['per_rank'][0].update(input_tokens=1)),('metric_boundary',lambda p:p['sustained_runtime'].update(metric_boundary='synthetic_changed')),('private_optin',lambda p:p['two_buffer_prefetch'].update(root_admitted=False))]:
  r=run(mutation=mutation);assert r['error'] and r['counters']['manifest_calls']==0;negatives.append(dict(name=name,error=r['error'],MF_written=False))
 for stage in ('packet','helper'):
  r=run(review_failure=stage);assert r['error'] and not r['counters']['writes'];negatives.append(dict(name=stage+'_review_not_passed',error=r['error'],MF_written=False))
 review=positive['records'][str(H/(P+'root-source-review-v1.json'))];admitted=positive['records'][str(w.APS['integration'])];manifest=positive['records'][str(H/(P+'queue-manifest-integration-v1.json'))]
 assert review['reviewed_source_sha256']==published
 assert admitted['source_sha256']=={**prep['source_sha256'],str(prep_path):hashlib.sha256(prep_raw).hexdigest(),admitted['root_source_admission']['path']:admitted['root_source_admission']['sha256']}
 assert manifest['source_sha256']=={**admitted['source_sha256'],str(w.APS['integration']):hashlib.sha256(encoded(admitted)).hexdigest()}
 assert admitted['root_binding']==prep['root_binding'] and admitted['original_corpus']==prep['original_corpus'] and admitted['GPU_UUIDs']==prep['GPU_UUIDs']
 assert not any(k in admitted for k in ('hardware_aware_placement','gate_up_base_cache','combined_profile','backward_prefetch_prerequisites'))
 assert all(admitted[k] is False for k in ('numerical_qualified','training_quality_qualified','broader_quality_qualified','performance_qualified'))
 observed=[p for p in reads if p.endswith('.py')];declared=set(prep['source_sha256'])|{str(HELPER),str(Path(__file__).resolve())};assert not set(observed)-declared
 assert not any(n in sys.modules for n in ('torch','triton','numpy','transformers','safetensors','pynvml'))
 result=dict(schema='prepared_matching_control_admission_helper_RAM_source_proof_v1',passed=True,source_review_passed=None,independent_author_review_earned=False,
  helper=helper_pin,PREP=ref(prep_path),proof_source=proof_pin,guide=guide_pin,mandatory_ten=critical,
  gates=dict(exact_helper_main_RAM=True,full_current_worker_admission=True,actual_original_manifest_validate=True,complete_published_provider_map=True,ten_input_and_emitted_provider_omissions_reject=True,AP_exact_PREP_plus_PREP_and_root_review=True,MF_exact_AP_plus_APpin=True,matching_control_protected_fields_preserved=True,no_placement_cache_backward_profile_optin=True,review_failures_reject_before_writes=True,callbacks_restored=True,no_external_admission_or_artifacts=True),
  positive=dict(counters=positive['counters'],AP_source_count=len(admitted['source_sha256']),MF_source_count=len(manifest['source_sha256']),published_source_count=len(published)),negative_controls=negatives,
  reviewed_source_sha256=published,observed_imported_source_paths=observed,
  fixture_scope='Exact helper main, composed current worker.admission/combined_admission/pinned-record, and original queue.validate execute. Future independent review records, affinity/timers, canonical outputs/stat/hash storage are strict RAM collaborators. Pristine/combined predecessor AP metadata are read as source plans; four prerequisite runtime/finite bodies and historical admissions are source-contract descriptors with exact declared references. No actual prerequisite runtime/finite or archive/state/trace/model/GPU reads occur. Declared registry hashes are metadata collaborators; mandatory ten and new helper/proof/guide bytes are checked. This author proof earns no independent review or actual source admission.',
  canonical_writes=0,actual_admission_executed=False,framework_imports=0,GPU_calls=0,actual_job_archive_trace_state_tensor_bytes=0,
  remaining_holds=['Independent packet and helper reviews','Root actual source rehash/admission and canonical AP/MF','Matching-control actual reader and exclusive resource admission','Actual original-six fit/runtime/finite and numerical/accounting closure','Comparable timing/energy and all quality; no600s or25% claim'],
  resources=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_cap_bytes=512<<20,wall_cap_seconds=60,source_metadata_bytes=sum(reads.values()),source_metadata_cap=32<<20,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),utc=datetime.now(timezone.utc).isoformat())
 assert not OUTPUT.exists();OUTPUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(passed=True,gates=len(result['gates']),negative_controls=len(negatives),receipt=ref(OUTPUT),resources=result['resources'])))
if __name__=='__main__':main()
