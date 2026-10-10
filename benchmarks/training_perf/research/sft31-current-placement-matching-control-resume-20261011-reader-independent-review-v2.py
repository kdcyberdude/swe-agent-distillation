"""Independent narrow source-only matching-reader entry recovery review."""
import ast,builtins,contextlib,hashlib,io,json,os,resource,sys,tempfile,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import ModuleType,FunctionType,SimpleNamespace
H=Path(__file__).resolve().parent;ROOT=H.parents[2];P='sft31-current-placement-matching-control-resume-20261011-'
OUTPUT=H/(P+'reader-independent-review-v2.json');GUIDE=OUTPUT.with_suffix('.md')
EXPECTED={'reader-v2.py':'27a454191d97989ae3cd1b6f94992576d743091eaae2b41064118224717296e7','reader-proof-v2.py':'6ab466cc964f3595f8fd07fbb9741f510c48d3d31deb337b3d21d49602752ff7','reader-proof-v2.json':'7487266dfd1404839628bf75bc477ccc6744a053917cb8148be87ecafbd8a9cc','reader-preparation-v2.json':'7487266dfd1404839628bf75bc477ccc6744a053917cb8148be87ecafbd8a9cc','reader-guide-v2.md':'5cdca9ce2e1483d04677ad6e71bc1cdb9ae478e462b9f590b4d6feb275a4c4da'}
def load(path,name):
 m=ModuleType(name);m.__file__=str(path);exec(compile(path.read_bytes(),str(path),'exec'),vars(m));return m
def pin(path):
 path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def rejects(call):
 try:call()
 except (ValueError,KeyError,AssertionError) as e:return dict(type=type(e).__name__,message=str(e))
 raise AssertionError('Unsafe entry recovery accepted')
def main():
 started=time.monotonic();assert os.sched_getaffinity(0)=={43} and os.environ['CUDA_VISIBLE_DEVICES']==''
 assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
 resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);resource.setrlimit(resource.RLIMIT_CPU,(59,59));sys.dont_write_bytecode=True
 sys.pycache_prefix='/tmp/MC2_independent_no_pyc_'+str(os.getpid());tempfile.tempdir='/tmp';reads={};temporary=[];original_temp=tempfile.TemporaryDirectory
 class Temporary(original_temp):
  def __enter__(self):name=super().__enter__();temporary.append(Path(name).resolve());return name
 tempfile.TemporaryDirectory=Temporary
 def audit(event,args):
  if event=='import':assert str(args[0]).split('.')[0] not in ('torch','triton','numpy','safetensors','transformers','pynvml')
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
  writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing:assert path in (OUTPUT,GUIDE) or any(path.is_relative_to(t) for t in temporary);return
  if any(path.is_relative_to(t) for t in temporary) or not path.is_relative_to(ROOT) or not path.exists():return
  assert path.is_relative_to(H) and path.suffix in ('.py','.json','.md') and path.stat().st_size<=2<<20
  assert not any(s in path.name for s in ('reader-failure','reader-root-review','reader-source-closure','reader-runtime-closure','reader-finite-','actual-source-closure','actual-runtime-closure','actual-finite'))
  reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=16<<20
 sys.addaudithook(audit);assets={}
 for name,digest in EXPECTED.items():
  path=H/(P+name);r=pin(path);assert r['sha256']==digest and path.stat().st_mode&0o777==0o444;assets[r['path']]=r
 prepared=json.loads((H/(P+'reader-preparation-v2.json')).read_bytes());prior_review=pin(H/(P+'reader-independent-review-v1.json'))
 assert prior_review['sha256']=='0e3e7e492e50b17b40c63f3d608e3940466a08200d27b4d2a3d2c972508069ba'
 assert json.loads(Path(prior_review['path']).read_bytes())['source_review_passed']
 w=load(H/(P+'reader-v2.py'),'independent_MC2');before=[];transform=w.routed_source
 def changed(source,base):before.append(source);return transform(source,base)
 w.routed_source=changed;reader,provider=w.load();base=reader._matching_base
 expected=before[0]
 for key,suffix in (('ROOT_REVIEW','root-review'),('SOURCE','source-closure'),('OUTPUT','runtime-closure'),('FINITE_GATE','finite-gate'),('FINITE','finite-closure')):
  line=next(s for s in expected.splitlines() if s.startswith(key+' = H /'));expected=expected.replace(line,key+' = H / '+repr(P+'reader-'+suffix+'-v2.json'),1)
 assert reader._composed_source==expected
 captured=[];compile_original=getattr(reader,'compile',builtins.compile)
 def capture(source,filename,*args,**kwargs):captured.append((filename,source));return compile_original(source,filename,*args,**kwargs)
 reader.compile=capture;runtime,helpers,_,controller,worker=reader.bind();reader.compile=compile_original
 finite=next(s for f,s in captured if f.endswith(':whole_Adam6_finite_inverse'));assert hashlib.sha256(finite.encode()).hexdigest()==prepared['unchanged_finite_source_sha256']=='eaf2c7a28967baf1a1a931f6ef66190907e9fca15bff8eb4e3a903faf67e5191'
 assert reader.COST==prepared['future_cost'] and reader.training_counts(6)==prepared['expected_counts']
 assert w.FAILURE1['bytes']==430 and w.FAILURE1['sha256']=='ded227b62577ced5953639ec649991f44aad8d8b482a060f2802eac103daa43b'
 assert w.PERMIT1['bytes']==6678 and w.PERMIT1['sha256']=='50a14e1a18bfbc1e82bd46a55c88989a48343267e341e8c217e98e11ed024c06'
 failure=dict(schema='matching_control_original6_reader_failure_v1',passed=False,exception_type='ValueError',exception='One root-reviewed closure after released leases',retained_finite_gate=None,GPU_calls=0,qualification_promoted=False)
 prior=dict(reader=w.BASE,source_review_passed=True,root_authorized_after_C0=True,leases_released=True,exactly_one_finite_pass_authorized=True,finite_payload_hard_bytes=351104240,cost=reader.COST,GPU_AP=base.GPU_AP,GPU_MF=base.GPU_MF,GPU_source_admission=base.GPU_SOURCE_ADMISSION,job_label=reader.JOB_LABEL,lease_provider=base.LEASE,state_descriptor_provider=base.STATE,root_admission_helper=base.ROOT_HELPER)
 contract={**prior,'reader':assets[str(H/(P+'reader-v2.py'))],'entry_preflight_failure':w.FAILURE1,'prior_root_runtime_review':w.PERMIT1,'entry_preflight_recovery_authorized':True}
 existing=set();original_path=w.Path
 class RAMPath(type(Path())):
  def exists(self):assert str(self) in w.OLD_OUTPUTS;return str(self) in existing
 w.Path=RAMPath
 class Meta:
  def __init__(self):self.calls=[]
  def pinned(self,ref):
   self.calls.append(ref)
   if ref==w.FAILURE1:return deepcopy(failure)
   if ref==w.PERMIT1:return deepcopy(prior)
   assert ref in (base.LEASE,base.STATE,base.ROOT_HELPER);return {}
 negatives=[]
 try:
  w.entry_recovery(contract,Meta(),base)
  for key in sorted(base.REQUIRED_KEYS|w.RECOVERY_KEYS):
   meta=Meta();error=rejects(lambda:w.entry_recovery({k:v for k,v in contract.items() if k!=key},meta,base));assert not meta.calls;negatives.append(dict(name='missing_'+key,error=error,provider_reads=0))
  for key in ('entry_preflight_failure','prior_root_runtime_review'):
   bad=deepcopy(contract);bad[key]['sha256']='0'*64;meta=Meta();error=rejects(lambda:w.entry_recovery(bad,meta,base));assert not meta.calls;negatives.append(dict(name='wrong_'+key,error=error))
  for key,value in [('schema','generic_failure'),('exception','late_source_failure'),('exception_type','RuntimeError'),('retained_finite_gate',{'sha256':'0'*64}),('passed',True),('GPU_calls',1),('qualification_promoted',True)]:
   saved=failure[key];failure[key]=value;error=rejects(lambda:w.entry_recovery(contract,Meta(),base));failure[key]=saved;negatives.append(dict(name='failure_'+key,error=error))
  for path in w.OLD_OUTPUTS:
   existing.add(path);error=rejects(lambda:w.entry_recovery(contract,Meta(),base));existing.clear();negatives.append(dict(name='prior_output',path=path,error=error))
  for key,value in [('exactly_one_finite_pass_authorized',False),('finite_payload_hard_bytes',0),('reader',{**w.BASE,'sha256':'0'*64}),('cost',{**reader.COST,'finite_payload_bytes':0}),('GPU_AP',{**base.GPU_AP,'sha256':'0'*64})]:
   saved=prior[key];prior[key]=value;error=rejects(lambda:w.entry_recovery(contract,Meta(),base));prior[key]=saved;negatives.append(dict(name='prior_permit_'+key,error=error))
  error=rejects(lambda:w.entry_recovery({**contract,'entry_preflight_recovery_authorized':False},Meta(),base));negatives.append(dict(name='unauthorized_recovery',error=error))
  with tempfile.TemporaryDirectory(prefix='independent_MC2_entry_') as directory:
   root=Path(directory);phase=[];ns={**vars(reader),'ROOT_REVIEW':root/'review.json',**{k:root/k for k in ('SOURCE','OUTPUT','FINITE_GATE','FINITE')},'os':SimpleNamespace(sched_getaffinity=lambda _:{46},environ=os.environ)}
   def bind_forbidden():phase.append('bind');raise AssertionError('Preflight must stop before bind')
   ns['bind']=bind_forbidden;main_code=FunctionType(reader.main.__code__,ns,argdefs=reader.main.__defaults__);argv=sys.argv;sys.argv=['source_only','--run','--leases-released','--root-review','relative.json']
   try:error=rejects(main_code);assert error['message']==failure['exception'] and not phase
   finally:sys.argv=argv
  physical_path=H/'sft31-current-hardware-aware-placement-current-resume-20261011-reader-proof-v1.py';raw=physical_path.read_bytes();assert hashlib.sha256(raw).hexdigest()=='648b5b921115645666eaf36ed2e7a2476de3c914e8019e13038cc83274b06678'
  node=next(n for n in ast.parse(raw) .body if isinstance(n,ast.FunctionDef) and n.name=='physical_entry');physical=ast.get_source_segment(raw.decode(),node)
  physical=base.change(physical,[("path=H/(P+'reader-v1.py')","path=H/(P+'reader-v2.py')"),("def checked(review,meta):wrapper.root_review_contract(review,meta);seen.append('complete12keys')","def checked(review,meta):reader._root_review_contract(review,meta);seen.append('complete15keys')"),("def pinned(self,ref):seen.append('pin');return {}","def pinned(self,ref):seen.append('pin');return deepcopy(failure if ref==wrapper.FAILURE1 else prior if ref==wrapper.PERMIT1 else {})"),("['review','pin','pin','pin','complete12keys','pin','before_close']","['review','pin','pin','pin','pin','pin','complete15keys','pin','before_close']")])
  scope={**globals(),'failure':failure,'prior':prior};exec(compile(physical,'<independent_MC2_physical_entry>','exec'),scope);entry=scope['physical_entry'](w,reader,provider,contract)
 finally:w.Path=original_path
 command=prepared['future_command'];assert command[command.index('--root-review')+1]==str(reader.ROOT_REVIEW) and Path(command[command.index('--root-review')+1]).is_absolute()
 assert command[command.index('-B')+1]==str(H/(P+'reader-v2.py'))
 argv=sys.argv
 try:
  sys.argv=['source_only'];buf=io.StringIO()
  with contextlib.redirect_stdout(buf):exec(compile((H/(P+'reader-v2.py')).read_bytes(),'physical_MC2_default_off','exec'),dict(__name__='__main__',__file__=str(H/(P+'reader-v2.py'))))
  assert json.loads(buf.getvalue())==dict(default_off=True,payload_bytes=0,GPU_calls=0)
 finally:sys.argv=argv
 assert not any(n in sys.modules for n in ('torch','triton','numpy','safetensors','transformers','pynvml'))
 reviewed={**{p:r['sha256'] for p,r in assets.items()},**{p:pin(p)['sha256'] for p in reads if p.endswith('.py')}}
 gates=dict(exact_frozen_V2_packet=True,whole_source_only_five_output_identity_changes=True,exact430B_failure_and6678B_permit_pin_contract=True,complete15_keys_before_provider_reads=True,unknown_failures_and_prior_finite_or_any_output_reject=True,original_permit_GPU_cost_and_onefinite_authorization_preserved=True,actual_relative_firstguard_zero_bind_phase=True,physical_absolute_15key_entry_before_close=True,absolute_command_and_new_reserved_output_namespace=True,V1_review_and_finite_runtime_math_count_cost_evidence_reused=True,no_actual_artifacts_framework_GPU_reads=True)
 result=dict(schema='independent_MC_exact_prephase_entry_recovery_reader_source_review_v2',source_review_passed=True,passed=True,blockers=[],gates=gates,reviewed_source_sha256=reviewed,packet_pins=assets,prior_independent_reader_review=prior_review,prior_failure=w.FAILURE1,prior_root_runtime_review=w.PERMIT1,negative_controls=negatives,physical_entry=entry,unchanged_finite_source_sha256=hashlib.sha256(finite.encode()).hexdigest(),reused_export_controls=prepared['export_controls'],future_cost=reader.COST,future_command=command,
  scope='Independent narrow sibling V2 entry successor review. Retained failure/permit fields are strict declared metadata collaborators with exact fixed SHA/byte references; actual historical files are not reopened. Real main proves this first path guard precedes bind/source/runtime/finite; physical absolute entry executes complete15-key gate and stops preclose. Only five output constants change, finite body and all unchanged V1 source/runtime/arithmetic/provider controls and export evidence are reused. No generic failure waiver or repeated finite pass.',actual_job_archive_runtime_state_tensor_trace_bytes=0,actual_finite_calls=0,framework_imports=0,GPU_calls=0,all_qualification_held=True,actual_readout_held=True,resources=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_cap_bytes=512<<20,wall_cap_seconds=60,source_metadata_bytes=sum(reads.values()),source_metadata_cap=16<<20,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),utc=datetime.now(timezone.utc).isoformat())
 assert not OUTPUT.exists() and not GUIDE.exists();OUTPUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');GUIDE.write_text('MC reader V2 independent source review PASS.\n\nThis is limited to the exact pinned430-byte V1 first-entry rejection and6678-byte original root permit. Complete15 keys and explicit authorization precede provider access; unknown failure types/messages, any retained finite gate, every old source/runtime/finite output and changed GPU/cost/one-pass permit identities reject. The actual relative CLI guard stops before bind or actual phases; the physical absolute V2 entry passes the complete gate and stops preclose. Five output identities are the only closure-source changes.\n\nV1 PASS13/38 and unchanged finite/runtime/source/provider/export evidence are reused. The future command pins an absolute root-review path. No prior historical failure/permit bytes, actual job/archive/runtime/state/tensor/trace data, framework or GPU were read. Root actual permit, released leases, fresh source/runtime and exactly one finite pass remain required. No performance or quality promotion.\n')
 for path in (Path(__file__),OUTPUT,GUIDE):path.chmod(0o444)
 print(json.dumps(dict(passed=True,gates=len(gates),negatives=len(negatives),pins=[pin(p) for p in (Path(__file__),OUTPUT,GUIDE)],resources=result['resources'])))
if __name__=='__main__':main()
