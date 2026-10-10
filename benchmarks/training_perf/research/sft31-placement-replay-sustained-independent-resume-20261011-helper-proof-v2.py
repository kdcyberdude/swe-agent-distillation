"""Independent exact helper main/admission/manifest test; canonical writes in RAM."""
import ast,contextlib,hashlib,importlib.machinery,importlib.util,io,json,os,resource,sys,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import FunctionType,SimpleNamespace as NS
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='sft31-current-placement-replay-sustained-resume-20261011-'
I='sft31-placement-replay-sustained-independent-resume-20261011-'
HELPER=H/(P+'admission-helper-preparation-v4.py');REVIEW=H/(I+'review-v1.json')
OUTPUT=H/(P+'root-helper-independent-review-v1.json');MD=H/(I+'helper-review-v1.md')
DIGEST='2b359a68a84e239db9174de7b062e4879bc3fe66830748e561b72dcca9835931'
def load(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def encoded(record):return (json.dumps(record,sort_keys=True,indent=2)+'\n').encode()
def ref(path):
 path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def require(value,message):
 if not value:raise ValueError(message)
def main():
 started=time.monotonic();require(os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'CPU43/math1')
 resource.setrlimit(resource.RLIMIT_AS,(1<<30,)*2);resource.setrlimit(resource.RLIMIT_CPU,(115,115))
 sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/sustained_helper_independent_unused_'+str(os.getpid())
 reads={};source_cache={};original_open=Path.open
 def cached_open(path,mode='r',buffering=-1,encoding=None,errors=None,newline=None):
  p=path.resolve()
  if mode not in ('r','rb') or not p.is_relative_to(H) or p.suffix not in ('.py','.json','.md'):return original_open(path,mode,buffering,encoding,errors,newline)
  st=p.stat();identity=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
  if str(p) not in source_cache:
   with original_open(p,'rb') as stream:raw=stream.read()
   source_cache[str(p)]=(identity,raw)
  else:prior,raw=source_cache[str(p)];require(prior==identity,'Frozen source changed')
  return io.BytesIO(raw) if mode=='rb' else io.StringIO(raw.decode('utf8' if encoding in (None,'locale') else encoding,errors or 'strict'))
 Path.open=cached_open
 def audit(event,args):
  if event=='import':require(str(args[0]).split('.')[0] not in ('torch','triton','numpy','transformers','safetensors','pynvml'),'No framework imports')
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  p=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
  writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing:require(p in (OUTPUT,MD),'Canonical admission writes forbidden');return
  if not p.is_relative_to(ROOT) or not p.is_file():return
  require('/results/' not in str(p) and '/source_archive/' not in str(p) and '.trace.' not in p.name and not any(s in p.name for s in ('reader-source-closure','reader-runtime-closure','reader-finite','learner-runtime','learner-finite')),'No actual artifacts')
  require(p.suffix in ('.py','.json','.md','.pyi','.patch') and p.stat().st_size<=16<<20,'Source-only single cap')
  reads[str(p)]=reads.get(str(p),0)+p.stat().st_size;require(sum(reads.values())<=64<<20,'Source-only total cap')
 sys.addaudithook(audit)
 helper_pin=ref(HELPER);require(helper_pin['bytes']==9466 and helper_pin['sha256']==DIGEST,'Final helper pin')
 review_pin=ref(REVIEW);independent=json.loads(REVIEW.read_bytes());require(independent['source_review_passed'] and not independent['blockers'],'Frozen source review')
 helper=load(HELPER,'independent_exact_sustained_helper')
 worker=load(H/(P+'worker-v1.py'),'independent_helper_actual_worker')
 queue=load(ROOT/'benchmarks/training_perf/gpu_queue.py','independent_helper_actual_queue')
 prep_path=worker.PREPS['sustained'];prep_raw=prep_path.read_bytes();prep=json.loads(prep_raw)
 integration_path=worker.PREPS['integration'];integration_raw=integration_path.read_bytes();integration=json.loads(integration_raw)
 earned_path=worker.pristine.AP;earned_raw=earned_path.read_bytes();earned=json.loads(earned_raw)
 cb_path=H/(worker.CB+'admitted-v1.json');cb_raw=cb_path.read_bytes();cb_plan=json.loads(cb_raw)
 require(len(prep['source_sha256'])==670,'Complete frozen PREP registry')
 mandatory=[str(path) for path in (worker.ENTRY,H/(P+'controller-v1.py'),worker.INSTALLER,worker.CENTERED,H/(worker.GF+'candidate-v1.py'),worker.BINDING,worker.OWNER,H/(worker.TP+'worker-v3.py'),H/(worker.TP+'installer-v1.py'),H/(worker.TP+'candidate-v1.py'))]
 critical=[ref(path) for path in mandatory];require(all(prep['source_sha256'][r['path']]==r['sha256'] for r in critical),'Ten current provider pins')
 worker.validate_combined_transition(prep);worker.validate_mount_transition(prep,earned['checkpoint_identity'])
 original=dict(read=worker.read,sha=worker.sha,load=worker.load,pristine=worker.pristine.admission,pinned=worker.pristine.worker.base.pinned_record)
 path_original={key:getattr(Path,key) for key in ('read_bytes','read_text','write_text','stat','exists')};spec_original=importlib.util.spec_from_file_location
 sha_original=hashlib.sha256;quality=dict(fit=False,numerical=False,pilot=False,broader=False,performance=False)
 refs=prep['placement_prerequisites'];old=helper.OLD
 canonical={str(H/(P+name)) for name in ('root-integration-prerequisite-v1.json','root-source-review-v1.json','admitted-sustained-v1.json','queue-manifest-sustained-v1.json','root-actual-admission-v1.json')}
 helper_review_path=H/(P+'root-helper-independent-review-v1.json')
 counters={};memory={};hash_descriptors={};stat_override={};emitted_omit=None;ap_mutation=None
 def digest(raw):return sha_original(raw).hexdigest()
 def put(path,value,pin=None):
  key=str(Path(path).resolve());raw=encoded(value)
  if pin is not None:
   require(len(raw)<=pin['bytes'],'Synthetic record must fit declared descriptor');raw+=b' '*(pin['bytes']-len(raw));hash_descriptors[raw]=pin['sha256']
  memory[key]=raw
 def ram_read_bytes(path):
  key=str(path.resolve())
  if key in memory:counters['RAM_reads']+=1;return memory[key]
  return path_original['read_bytes'](path)
 def ram_read_text(path,encoding=None,errors=None):return ram_read_bytes(path).decode(encoding or 'utf8',errors or 'strict')
 def ram_stat(path,*args,**kwargs):
  key=str(path.absolute())
  if key in memory:
   try:actual=path_original['stat'](path,*args,**kwargs)
   except FileNotFoundError:return NS(st_size=stat_override.get(key,len(memory[key])))
   return NS(**{name:getattr(actual,name) for name in dir(actual) if name.startswith('st_') and name!='st_size'},st_size=stat_override.get(key,len(memory[key])))
  return path_original['stat'](path,*args,**kwargs)
 def ram_exists(path):
  key=str(path.absolute())
  if key in memory:return True
  if key in canonical:return False
  return path_original['exists'](path)
 def ram_write_text(path,text,*args,**kwargs):
  key=str(path.resolve());require(key in canonical and key not in memory,'RAM canonical append-only writes')
  value=json.loads(text)
  if key.endswith('root-source-review-v1.json') and emitted_omit:
   value['reviewed_source_sha256'].pop(emitted_omit)
   sys._getframe(1).f_locals['value']['reviewed_source_sha256'].pop(emitted_omit)
  if key.endswith('admitted-sustained-v1.json') and ap_mutation:ap_mutation(value)
  memory[key]=encoded(value);counters['writes'].append(key);return len(text)
 class DescriptorDigest:
  def __init__(self,raw):self.raw=bytes(raw)
  def hexdigest(self):return hash_descriptors[self.raw]
 def ram_hash(raw=b''):return DescriptorDigest(raw) if bytes(raw) in hash_descriptors else sha_original(raw)
 def ram_sha(path):return ram_hash(ram_read_bytes(Path(path))).hexdigest()
 def ram_read(path):return json.loads(ram_read_bytes(Path(path)))
 def pinned(record,label):
  path=Path(record['path']);require(record['sha256']==ram_sha(path) and record['bytes']==ram_stat(path).st_size,'Exact RAM pinned '+label);return ram_read(path)
 def cb_admission(path):require(path==cb_path,'Exact CB AP');counters['ancestor_admissions']+=1;return deepcopy(cb_plan)
 def original_admission(path):require(path==earned_path,'Exact pristine AP');counters['ancestor_admissions']+=1;return deepcopy(earned)
 cb=NS(AP=cb_path,admission=cb_admission,base=NS(pinned=pinned))
 def worker_load(path,name):
  require(Path(path)==H/(worker.CB+'worker-v1.py') and name=='untouched_actual_combined_admission','Only declared historical CB');return cb
 validator=FunctionType(queue.validate.__code__,{**queue.validate.__globals__,'sha':ram_sha},queue.validate.__name__,queue.validate.__defaults__);validator.__kwdefaults__=queue.validate.__kwdefaults__
 def checked_manifest(manifest):counters['manifest_calls']+=1;return validator(manifest)
 class Loader:
  def __init__(self,value):self.value=value
  def create_module(self,spec):return self.value
  def exec_module(self,value):require(value is self.value,'Exact bound module')
 def ram_spec(name,path,*args,**kwargs):
  path=Path(path)
  if path==worker.ENTRY:return importlib.machinery.ModuleSpec(name,Loader(worker))
  if path==ROOT/'benchmarks/training_perf/gpu_queue.py':return importlib.machinery.ModuleSpec(name,Loader(NS(validate=checked_manifest)))
  return spec_original(name,path,*args,**kwargs)
 def chmod(path,mode):require(str(Path(path).resolve()) in memory and mode==0o444,'Only RAM canonical freeze')
 def run(input_omit=None,output_omit=None,mutation=None,prerequisite_bad=None,blocked=False,oversize=False,cap=None):
  nonlocal memory,counters,hash_descriptors,stat_override,emitted_omit,ap_mutation
  memory={};hash_descriptors={};stat_override={};emitted_omit=output_omit;ap_mutation=mutation
  counters=dict(RAM_reads=0,writes=[],manifest_calls=0,ancestor_admissions=0)
  # Registry payloads are declared hash/stat descriptors, never actual source/payload reads.
  for name,expected in prep['source_sha256'].items():
   raw=('DECLARED_SOURCE_HASH_DESCRIPTOR:'+name).encode();memory[name]=raw;hash_descriptors[raw]=expected
  memory.update({path:raw for path,(_,raw) in source_cache.items()})
  memory.update({str(prep_path):prep_raw,str(integration_path):integration_raw,str(earned_path):earned_raw,str(cb_path):cb_raw,str(HELPER):Path(HELPER).read_bytes()})
  source_review=deepcopy(independent)
  if input_omit:source_review['reviewed_source_sha256'].pop(input_omit)
  if blocked:source_review['blockers']=['source-only negative']
  memory[str(REVIEW)]=encoded(source_review) if input_omit or blocked else path_original['read_bytes'](REVIEW)
  put(helper_review_path,dict(passed=True,helper=helper_pin,independent_source_review=dict(path=str(REVIEW),bytes=len(memory[str(REVIEW)]),sha256=digest(memory[str(REVIEW)]))))
  observation=dict(source_runtime_finite_integrity_verified=True,original_Adam_updates=6,all1320_Adam_step_scalars_exactly6=True,qualification=quality)
  runtime=dict(runtime_metadata_closure_passed=True,qualification=quality)
  finite=dict(passed=True,tensor_integrity_passed=True,gates=dict(finite=True),actual_runtime_metadata_closure=refs['combined_original6_runtime'],job_label=integration['job_label'],qualification=quality)
  if prerequisite_bad=='observation_updates':observation['original_Adam_updates']=5
  if prerequisite_bad=='observation_quality':observation['qualification']={**quality,'numerical':True}
  if prerequisite_bad=='runtime_cleanup':runtime['runtime_metadata_closure_passed']=False
  if prerequisite_bad=='finite':finite['tensor_integrity_passed']=False
  put(H/(old+'closed-observation-v1.json'),observation,refs['combined_original6_observation'])
  put(H/(old+'reader-runtime-closure-v1.json'),runtime,refs['combined_original6_runtime'])
  put(H/(old+'reader-source-closure-v1.json'),dict(source_closed=True),refs['combined_original6_source'])
  put(H/(old+'reader-finite-gate-v1.json'),dict(tensor_integrity_passed=True),refs['combined_original6_finite_gate'])
  put(H/(old+'reader-finite-closure-v1.json'),finite)
  prior=prep['current_MLP_prerequisites'];combined=prep['combined_actual_prerequisites']
  put(prior['runtime']['path'],dict(runtime_metadata_closure_passed=True,qualification=quality),prior['runtime'])
  put(prior['finite']['path'],dict(passed=True,tensor_integrity_passed=True,gates=dict(finite=True),job_label=earned['job_label'],actual_runtime_metadata_closure=prior['runtime'],qualification=quality),prior['finite'])
  put(combined['runtime']['path'],dict(combined_source_and_runtime_closure_passed=True,runtime_metadata_closure_passed=True,packing_fusion_fill_all6_passed=True,P2_runtime_order_all6_passed=True,qualification=quality),combined['runtime'])
  put(combined['finite']['path'],dict(tensor_integrity_passed=True,actual_productive_updates=1,qualification=quality),combined['finite'])
  if oversize:stat_override[next(iter(prep['source_sha256']))]=16*1024*1024+1
  worker.read,worker.sha,worker.load=ram_read,ram_sha,worker_load;worker.pristine.admission=original_admission;worker.pristine.worker.base.pinned_record=pinned
  Path.read_bytes,Path.read_text,Path.write_text,Path.stat,Path.exists=ram_read_bytes,ram_read_text,ram_write_text,ram_stat,ram_exists;importlib.util.spec_from_file_location=ram_spec
  g={**vars(helper),'hashlib':NS(sha256=ram_hash),'os':NS(sched_getaffinity=lambda _:{47},environ=os.environ,chmod=chmod),'resource':NS(RLIMIT_AS=resource.RLIMIT_AS,setrlimit=lambda *a:None),'signal':NS(SIGALRM=14,signal=lambda *a:None,alarm=lambda *a:None)}
  if cap is not None:g['CAP']=cap
  exact_main=FunctionType(helper.main.__code__,g,'main');error=None
  try:
   with contextlib.redirect_stdout(io.StringIO()):exact_main()
  except Exception as e:
   frames=[];tb=e.__traceback__
   while tb is not None:frames.append(dict(file=tb.tb_frame.f_code.co_filename,function=tb.tb_frame.f_code.co_name,line=tb.tb_lineno));tb=tb.tb_next
   error=dict(type=type(e).__name__,message=str(e),frames=frames)
  finally:
   for key,value in path_original.items():setattr(Path,key,value)
   importlib.util.spec_from_file_location=spec_original
   worker.read,worker.sha,worker.load=(original[k] for k in ('read','sha','load'));worker.pristine.admission=original['pristine'];worker.pristine.worker.base.pinned_record=original['pinned']
  return dict(error=error,counters=deepcopy(counters),records={key:json.loads(memory[key]) for key in counters['writes']})
 positive=run();require(positive['error'] is None,'Positive helper path: '+str(positive['error']))
 negatives=[]
 for provider in mandatory:
  for stage in ('input','emitted'):
   result=run(**({'input_omit':provider} if stage=='input' else {'output_omit':provider}))
   require(result['error'] and result['counters']['manifest_calls']==0,'Provider omission must precede manifest')
   if stage=='input':require(not result['counters']['writes'],'Input omissions must precede writes')
   negatives.append(dict(name=stage+'_mandatory_provider',path=provider,error=result['error']))
 for bad in ('observation_updates','observation_quality','runtime_cleanup','finite'):
  result=run(prerequisite_bad=bad);require(result['error'] and not result['counters']['writes'],'Original-six gate rejects before canonical writes');negatives.append(dict(name=bad,error=result['error']))
 for name,mutation in [('extra_AP_source',lambda p:p['source_sha256'].update({str(HELPER):DIGEST})),('cache_optin_off',lambda p:p['gate_up_base_cache'].update(root_admitted=False)),('budget_changed',lambda p:p['budget'].update(queue_seconds=1001)),('duration_changed',lambda p:p['sustained_runtime'].update(productive_seconds_min=599)),('UUID_order',lambda p:p['GPU_UUIDs'].reverse())]:
  result=run(mutation=mutation);require(result['error'] and result['counters']['manifest_calls']==0,'Protected admission negative');negatives.append(dict(name=name,error=result['error']))
 for name,args in [('blocked_source_review',dict(blocked=True)),('source_single_cap',dict(oversize=True)),('source_total_cap',dict(cap=1))]:
  result=run(**args);require(result['error'] and not result['counters']['writes'],'Bounded early rejection');negatives.append(dict(name=name,error=result['error']))
 records=positive['records'];review=records[str(H/(P+'root-source-review-v1.json'))];admitted=records[str(worker.APS['sustained'])];manifest=records[str(H/(P+'queue-manifest-sustained-v1.json'))];receipt=records[str(H/(P+'root-actual-admission-v1.json'))]
 require(review['reviewed_source_sha256']=={**prep['source_sha256'],str(HELPER):DIGEST},'Root exact published provider map')
 require(admitted['source_sha256']=={**prep['source_sha256'],str(prep_path):digest(prep_raw),admitted['root_source_admission']['path']:admitted['root_source_admission']['sha256']},'AP exact protected PREP+PREPpin+rootreview')
 require(manifest['source_sha256']=={**admitted['source_sha256'],str(worker.APS['sustained']):digest(encoded(admitted))},'MF exact AP+APpin')
 require(receipt['mode']=='sustained' and receipt['actual_productive_updates_required'] is None and receipt['productive_seconds_required_min']==600 and receipt['actual_productive_updates_max']==512,'Actual-N receipt declarations')
 require(all(Path.__dict__[key] is value for key,value in path_original.items()) and worker.read is original['read'] and worker.sha is original['sha'],'Temporary callbacks restored')
 # Only the exact <=64B current boot identity read extends the frozen helper.
 v3=(H/(P+'admission-helper-preparation-v3.py')).read_text();v4=HELPER.read_text()
 inverse=v4.replace(" or path == Path('/proc/sys/kernel/random/boot_id')",'',1).replace("        if path == Path('/proc/sys/kernel/random/boot_id'):\n            assert len(data) <= 64\n",'',1)
 require(inverse==v3,'Exact boot guard helper whole inverse')
 bounded=next(n for n in next(n for n in ast.parse(v4).body if isinstance(n,ast.FunctionDef) and n.name=='main').body if isinstance(n,ast.FunctionDef) and n.name=='bounded_bytes')
 class DescriptorPath:
  def __init__(self,name):self.name=name;self.suffix=Path(name).suffix
  def stat(self):return NS(st_size=0)
  def resolve(self):return self
  def __str__(self):return self.name
  def __eq__(self,other):return isinstance(other,DescriptorPath) and self.name==other.name
 access=[];data=[b'current-source-only-boot-id\n']
 scope=dict(Path=DescriptorPath,reads=[0],CAP=192<<20,allowed_source_paths=set(prep['source_sha256']),original_read_bytes=lambda path:(access.append(str(path)) or data[0]))
 exec(compile(ast.Module(body=[bounded],type_ignores=[]),str(HELPER)+':independent_exact_boot_read_guard','exec'),scope)
 require(scope['bounded_bytes'](DescriptorPath('/proc/sys/kernel/random/boot_id'))==data[0],'Exact boot identity allowed')
 for name,payload in [('/proc/sys/kernel/random/uuid',b'x'),('/proc/self/stat',b'x'),('/proc/sys/kernel/random/boot_id',b'x'*65)]:
  data[0]=payload;before=len(access);error=None
  try:scope['bounded_bytes'](DescriptorPath(name))
  except AssertionError:error=True
  require(error is True,'Unsupported/oversized proc descriptor rejects')
  require(len(access)==before+(1 if name.endswith('boot_id') else 0),'Unsupported proc rejects before read')
  negatives.append(dict(name='exact_proc_scope_'+name,error=dict(type='AssertionError',message='Unsupported path or boot identity longer than64B')))
 gates=dict(exact_final_helper_pin=True,exact_main_actual_worker_admission_original_manifest_RAM=True,complete670_published_provider_map=True,ten_input_and_emitted_provider_omissions_reject=True,exact_AP_and_MF_source_registry=True,original_closed_six_prerequisite_gates=True,protected_duration_budget_UUID_cache_switches=True,all_registry_extensions_and_exact_BINARY_allowlist_accepted=True,bounded_single_and_total_source_reads_reject=True,source_review_failure_rejects_before_writes=True,actual_N_receipt_declarations_and_exact_V3_inverse=True,exact_boot_identity_only_and_64B_controls=True,all_callbacks_restored_no_canonical_writes=True)
 report=dict(schema='placement_replay_sustained_independent_root_helper_review_v1',passed=True,source_review_passed=True,helper=helper_pin,independent_source_review=review_pin,blockers=[],gates=gates,negative_controls=negatives,positive=positive['counters'],AP_source_count=len(admitted['source_sha256']),MF_source_count=len(manifest['source_sha256']),reviewed_source_sha256=review['reviewed_source_sha256'],
  fixture_scope='Exact final helper.main, composed sustained worker.admission/combined_admission and original queue.validate execute. Strict declared RAM source bytes/hash/stat witnesses replace the full registry and actual prerequisite readouts; ancestor AP bodies are read only as source plans. These witnesses test contracts and do not verify actual registry bytes or actual source/runtime/finite receipts. Canonical records and chmod are RAM-only. Affinity47/timers are source-only collaborators; actual execution is CPU43. No model/framework/GPU/archive/state/trace or actual job reads.',
  actual_root_admission=False,canonical_disk_writes=0,framework_imports=0,GPU_calls=0,tensor_payload_reads=0,dispatch_allowed=False,qualification='ALL_HELD',remaining_holds=['Root actual bounded full-registry/source hash and current original-six runtime/one-finite prerequisite closure','Actual AP/MF/admission outputs, current UUID/leases/resource/cost enforcement','Separately reviewed dynamic-N actual source/runtime/one-terminal-finite reader','Actual600s sustained measurement/cache fit/numerical/quality/comparable gain'],resources=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_cap_bytes=1<<30,wall_cap_seconds=120,source_cap_bytes=64<<20,single_cap_bytes=16<<20,actual_source_metadata_bytes=sum(reads.values()),wall_seconds=time.monotonic()-started,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),utc=datetime.now(timezone.utc).isoformat())
 Path.open=original_open;require(not OUTPUT.exists() and not MD.exists(),'Append-only reviews');OUTPUT.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 MD.write_text('Sustained root helper V4 independent source review PASS. Exact helper main, published670-entry source map, current sustained admission and original queue manifest validator execute with strict RAM metadata collaborators. Twenty missing-provider controls reject before manifest, four original-six prerequisite negatives reject before writes, and protected source registry/cache/duration/budget/UUID plus source-cap negatives reject. Canonical writes and chmod remain in RAM; callbacks restore even on failures. Receipt declares sustained mode and dynamic actualN correctly. Full V3 inverse removes only the exact current boot identity allowance and its64B post-read guard; neighboring proc paths reject before reads.\n\nThis checks source contracts, not real registry hashes or actual readout bodies. Root must execute bounded actual full source/prerequisite admission and enforce current exclusive UUID/lease/resource/cost conditions. Actual sustained fit, numerical/quality,600s MFU, comparable gain and dispatch remain held. No model/framework/GPU/archive/state/trace or actual job reads.\n')
 print(json.dumps(dict(passed=True,gates=len(gates),negatives=len(negatives),resources=report['resources'])))
if __name__=='__main__':main()
