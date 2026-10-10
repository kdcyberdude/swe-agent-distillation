"""Focused independent physical-entry recovery review; all phase writes stay in RAM."""
import ast,builtins,contextlib,copy,hashlib,importlib.machinery,io,json,os,resource,signal,sys,time,types
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
P='sft31-placement-replay-sustained-reader-resume-20261011-'
I='sft31-placement-replay-sustained-reader-independent-resume-20261011-'
OUT=H/(I+'review-v2.json');MD=H/(I+'review-v2.md')
EXPECTED={'reader-v2.py':(4665,'f21e0ce4142d91201228d1ffddb34f0c8c33395519e5f0c3ab0023ffec4809a6'),
 'reader-proof-v2.py':(10602,'af4deab0246ac7ce7a690511335977d4c54cacf9dcbb79c9d7fe6397df35aec6'),
 'reader-proof-v2.json':(21719,'7e7afc86ee3bf12cb1391fc4476b13d146e1ce5ffa6e2aa2b6889a24d08ecc09'),
 'preparation-v2.json':(37183,'5407f6b685284a886dce9dbe85575ee8c30b51737d21ff31c9bd34a75bf326fc'),
 'guide-v2.md':(2324,'57d29428366778db61a9d6205917a151773fa473e93f8a7785125dc1b17397f7')}
def require(value,message):
 if not value:raise ValueError(message)
def main():
 started=time.monotonic();require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'CPU44/math1/empty CUDA')
 resource.setrlimit(resource.RLIMIT_AS,(1<<30,)*2);resource.setrlimit(resource.RLIMIT_CPU,(115,115));signal.alarm(120)
 sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/'+I+'source-only-cache'
 allowed={H/(P+n) for n in EXPECTED}|{H/(P+n) for n in ('reader-v1.py','root-review-v1.json','failure-v1.json','reader-proof-v1.json')}|{H/(I+'review-v1.json'),H/'sft31-sustained-root-readout-prep-resume-20261011-root-cost-v1.json'}
 reads={};realbytes=Path.read_bytes;realopen=Path.open
 def audit(event,args):
  if event=='import':require(str(args[0]).split('.')[0] not in ('torch','triton','numpy','transformers','safetensors','vllm','pynvml'),'No framework imports')
  if event in ('subprocess.Popen','os.system','socket.connect'):raise ValueError('No processes/services/network')
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=Path(os.fsdecode(args[0])).absolute();mode,flags=args[1:3]
  writing=isinstance(mode,str) and any(c in mode for c in 'wax+') or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing:require(path in (OUT,MD),'Only owned review outputs');return
  if path.is_relative_to(ROOT):
   source_metadata=path.suffix=='.json' and ('-prepare-' in path.name or '-preparation-' in path.name)
   require(path.is_relative_to(H) and (path.suffix=='.py' or source_metadata or path in allowed or path.name=='sft31-current-hardware-aware-placement-resume-20261010-policy-v1.json'),'No actual job/archive/state/trace reads: '+path.name)
   size=os.stat(path).st_size;require(size<=2<<20,'Single source/metadata2MiB');reads[str(path)]=reads.get(str(path),0)+size;require(sum(reads.values())<=32<<20,'Source/metadata32MiB')
  else:require(not str(path).startswith(('/proc/','/dev/')),'No live runtime/device reads')
 sys.addaudithook(audit)
 def pin(path):
  raw=realbytes(path);return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
 packet={n:pin(H/(P+n)) for n in EXPECTED}
 for name,(size,digest) in EXPECTED.items():require((packet[name]['bytes'],packet[name]['sha256'])==(size,digest) and (H/(P+name)).stat().st_mode&0o222==0,'Exact frozen packet '+name)
 prep=json.loads(realbytes(H/(P+'preparation-v2.json')));author=json.loads(realbytes(H/(P+'reader-proof-v2.json')))
 prior_review=pin(H/(I+'review-v1.json'));prior=json.loads(realbytes(Path(prior_review['path'])))
 require(prior['source_review_passed'] is True and author['passed'] is True and author['actual_source_runtime_finite_phases']==0,'Reused source controls, no actual-phase claim')
 fixture=types.ModuleType('independent_recovery_fixture');fixture.__file__=str(H/(P+'reader-proof-v2.py'))
 exec(compile(realbytes(Path(fixture.__file__)),fixture.__file__,'exec'),vars(fixture))
 review=json.loads(fixture.source(H/(P+'root-review-v1.json')));failure=json.loads(fixture.source(H/(P+'failure-v1.json')))
 cost=json.loads(fixture.source(H/'sft31-sustained-root-readout-prep-resume-20261011-root-cost-v1.json'))
 require(review['cost']==cost['cost'] and failure['retained_finite_gate'] is None,'Exact retained cost/pre-source failure metadata')
 retained={n:fixture.pin(H/(P+n)) for n in ('root-review-v1.json','failure-v1.json')}
 oldargv=sys.argv[:];oldcode=importlib.machinery.SourceFileLoader.get_code;oldexec=builtins.exec;oldimport=builtins.__import__
 oldpaths=(Path.read_bytes,Path.read_text,Path.open,Path.exists,Path.stat)
 negatives=[];phase_calls=[]
 try:
  Path.read_bytes=fixture.source;Path.read_text=lambda p,*a,**k:fixture.source(p).decode();Path.open=fixture.probe_open;Path.exists=fixture.exists;Path.stat=fixture.stat
  builtins.exec=fixture.execution;builtins.__import__=fixture.imported
  importlib.machinery.SourceFileLoader.get_code=lambda loader,name:compile(fixture.source(Path(loader.path)),loader.path,'exec')
  module=types.ModuleType('independent_V2');module.__file__=str(H/(P+'reader-v2.py'))
  fixture.REAL_EXEC(compile(fixture.source(Path(module.__file__)),module.__file__,'exec'),vars(module))
  require(module._inverse==module._original and module.REQUIRED_KEYS==set(prep['required_root_preflight_keys']),'Whole frozen V1 inverse and all16 mandatory keys')
  require(len(module.REQUIRED_KEYS)==16 and module.ENTRY_RECOVERY==prep['retained_entry_recovery'],'Exact recovery pins only')
  require(prep['reader']==packet['reader-v2.py'] and prep['future_cost']==review['cost'],'Prepared current reader/cost exact')
  for name,pinvalue in prep['future_outputs'].items():require(pinvalue==str(H/(P+name+'-v2.json')),'Every V2 output namespace exact')
  command=prep['future_command'];require(command[-4:]==[str(H/(P+'reader-v2.py')),'--run','--root-runtime-review',str(H/(P+'root-review-v2.json'))],'Literal absolute future command')
  prior_module=types.ModuleType('independent_V1');prior_module.__file__=str(H/(P+'reader-v1.py'))
  fixture.REAL_EXEC(compile(fixture.source(Path(prior_module.__file__)),prior_module.__file__,'exec'),vars(prior_module))
  a,ap=prior_module.load();b,bp=module.load()
  expected=a._composed_source
  for before,after in module._changes:expected=expected.replace(before,after)
  require(b._composed_source==expected and b._placement_callback_source==a._placement_callback_source,'Actual composed runtime/source/finite definitions unchanged except output names')
  require(b.__file__==bp.__file__==module.__file__ and a.__file__!=module.__file__,'Actual main globals physical identity repaired')
  require(module.COST==prior_module.COST and module.JOB_LABEL==prior_module.JOB_LABEL and module.PREP==prior_module.PREP and module.ROOT_HELPER==prior_module.ROOT_HELPER,'Workload/providers/helper/COST unchanged')
  first=fixture.physical(1,review)
  require(first=='Exact root current-reader/source/runtime/finite cost admission' and 'cost_and_reader_identity_passed_before_source' not in fixture.EVENTS,'Known V1 mismatch reproduced before source: '+first)
  new=copy.deepcopy(review);new['reader']=packet['reader-v2.py'];new['pre_source_entry_recovery']=copy.deepcopy(module.ENTRY_RECOVERY)
  require(fixture.physical(2,new)=='sentinel','Actual V2 physical main reaches first-phase sentinel after unchanged gates')
  positive=copy.deepcopy(fixture.EVENTS);require(fixture.EVENTS.count('cost_and_reader_identity_passed_before_source')==1,'Exactly one pre-source sentinel')
  def rejected(name,value):
   result=fixture.physical(2,value);require(result!='sentinel' and 'cost_and_reader_identity_passed_before_source' not in fixture.EVENTS,'Negative before phase '+name);negatives.append(dict(name=name,error=result))
  for key in sorted(module.REQUIRED_KEYS):
   bad=copy.deepcopy(new);bad.pop(key);rejected('missing_'+key,bad)
  for key in ('root_authorized_after_C0','leases_released','source_review_passed'):
   bad=copy.deepcopy(new);bad[key]=False;rejected('false_'+key,bad)
  for key in ('GPU_AP','GPU_MF','GPU_source_admission','lease_provider','state_descriptor_provider','root_admission_helper','integration_prerequisite'):
   bad=copy.deepcopy(new);bad[key]['sha256']='0'*64;rejected('changed_'+key,bad)
  for key in ('placement_prerequisites','gate_up_cache_prerequisites'):
   bad=copy.deepcopy(new);bad[key]={};rejected('changed_'+key,bad)
  for key in ('failed_reader','failure','root_permit'):
   bad=copy.deepcopy(new);bad['pre_source_entry_recovery'][key]['sha256']='0'*64;rejected('different_recovery_'+key,bad)
  for key in ('source-closure','runtime-closure','finite-gate','finite-closure'):
   target=H/(P+key+'-v1.json');Path.exists=lambda p,target=target:True if Path(p)==target else fixture.exists(p)
   rejected('retained_V1_'+key,new)
  for key in ('source-closure','runtime-closure','finite-gate','finite-closure','failure'):
   target=H/(P+key+'-v2.json');fixture.RAM[str(target)]=b'{}';Path.exists=lambda p,target=target:True if Path(p)==target else fixture.exists(p)
   rejected('retained_V2_'+key,new)
   fixture.RAM.pop(str(target))
  Path.exists=fixture.exists
  oldfailure=H/(P+'failure-v1.json');fixture.RAM[str(oldfailure)]=b'{}';rejected('retained_failure_SHA_corrupt',new);fixture.RAM.pop(str(oldfailure))
  for version in (1,2):
   path=H/(P+f'reader-v{version}.py');sys.argv=[str(path)];capture=io.StringIO();before=len(fixture.WRITES)
   with contextlib.redirect_stdout(capture):fixture.REAL_EXEC(compile(fixture.source(path),str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
   require(json.loads(capture.getvalue())['default_off'] is True and len(fixture.WRITES)==before,'Sanitized physical defaultoff; zero outputs')
  require(not any(k in sys.modules for k in ('torch','triton','numpy','transformers','safetensors','vllm')),'No framework loaded')
 finally:
  Path.read_bytes,Path.read_text,Path.open,Path.exists,Path.stat=oldpaths;builtins.exec=oldexec;builtins.__import__=oldimport;importlib.machinery.SourceFileLoader.get_code=oldcode;sys.argv=oldargv
 gates=dict(exact_frozen_five_packet_pins=True,whole_V1_inverse_only_owned_outputs_and_recovery_seam=True,actual_composed_runtime_source_finite_bodies_unchanged=True,physical_main_globals_file_identity_corrected=True,exact_actual_prior_failure_permit_cost_metadata_bound=True,all16_preflight_keys_original_authorization_providers_prerequisites_mandatory=True,old_and_new_phase_outputs_and_failure_block_retry=True,default_off_sanitized_argv_and_RAM_only_failure_writes=True,literal_absolute_V2_command_and_outputs=True,actual_phase_sentinel_before_source_archive_runtime_finite=True)
 report=dict(schema='placement_replay_sustained_actualN_reader_independent_review_v2',source_review_passed=True,passed=True,blockers=[],gates=gates,packet_pins=packet,retained_entry_metadata=retained,reused_V1_independent_review=prior_review,reused_author_source_controls=packet['reader-proof-v2.json'],positive=positive,negative_controls=negatives,reviewed_source_sha256={v['path']:v['sha256'] for v in packet.values()},scope='Physical-entry identity recovery only. Actual source composition and issued prior permit/cost/failure metadata; CPU46/rlimit/signal are strict RAM descriptors, close is a sentinel before any phase. Prior V1 dynamics/counts/finite controls reused.',actual_source_archive_runtime_finite_phases=0,actual_GPU_calls=0,framework_imports=0,payload_bytes=0,dispatch_allowed=False,qualification_promoted=False,resources=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_cap_bytes=1<<30,wall_cap_seconds=120,source_metadata_cap_bytes=32<<20,single_source_cap_bytes=2<<20,source_metadata_bytes=sum(reads.values()),wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 require(not OUT.exists() and not MD.exists(),'New owned review files only');OUT.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
 MD.write_text('Sustained actual-N reader V2 independent source review PASS. The five packet pins are frozen and exact. Physical V1 reproduces the known cost/reader identity rejection; physical V2 binds both composed reader and provider to the current file, passes the unchanged guards and stops before source/archive/runtime/finite. The whole V1 source inverse changes only owned output identities and the declared entry-recovery seam. Actual composed source/runtime/finite bodies retain their prior implementation.\n\nAll16 keys remain mandatory. Exact prior failure/permit/COST pins, unchanged job/AP/MF/helper/provider/prerequisite identities, absent V1 phases and absent V2 phases/failure are required. Focused missing-key, authorization, source identity, corruption and retained-output negatives reject before the phase sentinel. Default-off argv is sanitized and every probe failure write stays in RAM; canonical outputs are never written.\n\nThis review uses the real issued compact V1 metadata plus strict CPU/resource descriptors. It does not execute an actual phase, finite scan, framework, GPU, queue or lease action. The root must issue the separate V2 permit and actual readout authorization. Original source/runtime/count/finite checks and all qualification gates remain mandatory.\n')
 print(json.dumps(dict(passed=True,gates=len(gates),negatives=len(negatives),resources=report['resources'])))
if __name__=='__main__':main()
