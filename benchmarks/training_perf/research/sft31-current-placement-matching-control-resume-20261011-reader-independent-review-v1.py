"""Independent focused source-only matching-control reader review."""
import ast,builtins,contextlib,hashlib,io,json,os,resource,sys,tempfile,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import ModuleType,SimpleNamespace,FunctionType
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
P='sft31-current-placement-matching-control-resume-20261011-'
OUTPUT=H/(P+'reader-independent-review-v1.json');GUIDE=OUTPUT.with_suffix('.md')
EXPECTED={'reader-v1.py':'819c12bae4e6434df8aa621066250c4c21e3a82059e25a10d7ec4cd238c0d9a4','reader-proof-v1.py':'e4d65bb69f5affd18d2a01364b6a774ed6c02d1924f2330dd112178e5ff22944','reader-proof-v1.json':'a674f8128532e1c4062b5f0a29c1690af6987ce81824fd03174ff6e249133b2e','reader-preparation-v1.json':'a674f8128532e1c4062b5f0a29c1690af6987ce81824fd03174ff6e249133b2e','reader-guide-v1.md':'4b9f0a535c54b3d5a8f7575b2bb5d3d94f38075f4697276784b8f6f879005859'}
def load(path,name):
 m=ModuleType(name);m.__file__=str(path);exec(compile(path.read_bytes(),str(path),'exec'),vars(m));return m
def pin(path):
 path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def definition(source,name):
 return next(n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
def rejects(call):
 try:call()
 except (ValueError,KeyError,AssertionError) as e:return dict(type=type(e).__name__,message=str(e))
 raise AssertionError('Unsafe source control accepted')
def main():
 started=time.monotonic();assert os.sched_getaffinity(0)=={43} and os.environ['CUDA_VISIBLE_DEVICES']==''
 assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
 resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);resource.setrlimit(resource.RLIMIT_CPU,(59,59))
 sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/independent_MC_reader_no_pyc_'+str(os.getpid());tempfile.tempdir='/tmp'
 temporary=[];original_temp=tempfile.TemporaryDirectory
 class Temporary(original_temp):
  def __enter__(self):name=super().__enter__();temporary.append(Path(name).resolve());return name
 tempfile.TemporaryDirectory=Temporary;reads={}
 def audit(event,args):
  if event=='import':assert str(args[0]).split('.')[0] not in ('torch','triton','numpy','safetensors','transformers','pynvml')
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
  writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing:assert path in (OUTPUT,GUIDE) or any(path.is_relative_to(t) for t in temporary);return
  if any(path.is_relative_to(t) for t in temporary) or not path.is_relative_to(ROOT) or not path.exists():return
  assert path.is_relative_to(H) and path.suffix in ('.py','.json','.md') and path.stat().st_size<=2<<20
  assert not any(s in path.name for s in ('reader-source-closure','reader-runtime-closure','reader-finite-closure','reader-finite-gate','reader-failure','actual-source-closure','actual-runtime-closure','actual-finite'))
  reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=32<<20
 sys.addaudithook(audit)
 assets={}
 for name,digest in EXPECTED.items():
  p=H/(P+name);r=pin(p);assert r['sha256']==digest and p.stat().st_mode&0o777==0o444;assets[r['path']]=r
 prepared=json.loads((H/(P+'reader-preparation-v1.json')).read_bytes());assert prepared['passed'] and all(prepared['gates'].values())
 wrapper=load(H/(P+'reader-v1.py'),'independent_matching_reader');reader,provider=wrapper.load()
 captured=[];original_compile=getattr(reader,'compile',builtins.compile)
 def capture(source,filename,*args,**kwargs):captured.append((filename,source));return original_compile(source,filename,*args,**kwargs)
 reader.compile=capture;runtime,helpers,source_close,controller,worker=reader.bind();reader.compile=original_compile
 finite=next(s for f,s in captured if f.endswith(':whole_Adam6_finite_inverse'));runtime_source=next(s for f,s in captured if f.endswith(':whole_TP_runtime_inverse'))
 assert hashlib.sha256(finite.encode()).hexdigest()==prepared['unchanged_finite_source_sha256']=='eaf2c7a28967baf1a1a931f6ef66190907e9fca15bff8eb4e3a903faf67e5191'
 assert "initials==[r['initial_adapter_sha256'] for r in prior_result['per_rank']]" in runtime_source
 assert "actual['initial_adapter_sha256']==prior_result['per_rank'][rank]['initial_adapter_sha256']" in runtime_source
 assert "actual['parameter_names']==prior_result['per_rank'][rank]['parameter_names']" in runtime_source
 assert 'placement_witness' not in runtime_source and 'recovery' not in runtime_source
 class SourceMeta:
  def read(self,path,expected=None):
   raw=Path(path).read_bytes()
   if expected:assert hashlib.sha256(raw).hexdigest()==expected['sha256']
   return json.loads(raw)
  def pinned(self,ref):assert pin(ref['path'])==ref;return self.read(ref['path'])
 source_meta=SourceMeta();current=wrapper.prepared_workload(source_meta);prior=source_meta.pinned(wrapper.PRIOR_PREP)
 plan=source_meta.pinned(wrapper.GPU_AP);manifest=source_meta.pinned(wrapper.GPU_MF);root=source_meta.pinned(wrapper.ROOT_SOURCE);admission=source_meta.pinned(wrapper.GPU_SOURCE_ADMISSION)
 assert len(current['source_sha256'])==609 and len(plan['source_sha256'])==611 and len(manifest['source_sha256'])==612
 contract={k:True for k in wrapper.REQUIRED_KEYS};contract.update(cost=reader.COST,job_label=reader.JOB_LABEL,reader=assets[str(H/(P+'reader-v1.py'))],lease_provider=wrapper.LEASE,state_descriptor_provider=wrapper.STATE,root_admission_helper=wrapper.ROOT_HELPER,GPU_AP=wrapper.GPU_AP,GPU_MF=wrapper.GPU_MF,GPU_source_admission=wrapper.GPU_SOURCE_ADMISSION)
 assert len(wrapper.REQUIRED_KEYS)==12
 negatives=[]
 class ContractMeta:
  def __init__(self):self.calls=[]
  def pinned(self,ref):self.calls.append(ref);return {}
 wrapper.root_review_contract(contract,ContractMeta())
 for key in sorted(wrapper.REQUIRED_KEYS):
  meta=ContractMeta();error=rejects(lambda:wrapper.root_review_contract({k:v for k,v in contract.items() if k!=key},meta));assert not meta.calls;negatives.append(dict(name='missing_root_'+key,error=error,reads_before_rejection=0))
 for key in ('GPU_AP','GPU_MF','GPU_source_admission','lease_provider','state_descriptor_provider','root_admission_helper'):
  bad=deepcopy(contract);bad[key]['sha256']='0'*64;meta=ContractMeta();error=rejects(lambda:wrapper.root_review_contract(bad,meta));assert not meta.calls;negatives.append(dict(name='wrong_pin_'+key,error=error))
 class RAMMeta:
  def __init__(self,changed=None):self.changed=changed
  def read(self,path,expected=None):assert str(path)==wrapper.PRIOR_PREP['path'];return deepcopy(prior)
  def pinned(self,ref):
   if ref==wrapper.PREP:return deepcopy(self.changed or current)
   assert ref==wrapper.GPU_SOURCE_ADMISSION;return deepcopy(admission)
 wrapper.source_admission_gate(RAMMeta(),contract,plan,manifest,root)
 for name in prepared['omitted_provider_controls']:
  altered=deepcopy(root);altered['reviewed_source_sha256'].pop(str(H/name));error=rejects(lambda:wrapper.source_admission_gate(RAMMeta(),contract,plan,manifest,altered));negatives.append(dict(name='missing_published_provider',provider=name,error=error))
 for label,mutate in [('corpus',lambda p:p['original_corpus']['batches'][0].update(global_target_tokens=1)),('UUID_order',lambda p:p['GPU_UUIDs'].reverse()),('tensor',lambda p:p['source_check'].update(executed_training_source_sha256='0'*64)),('cache_optin',lambda p:p['root_binding']['matching_control'].update(cache_enabled=True)),('assignment',lambda p:p['root_binding']['matching_control'].update(assignment='placement'))]:
  altered=deepcopy(current);mutate(altered);error=rejects(lambda:wrapper.prepared_workload(RAMMeta(altered)));negatives.append(dict(name='protected_'+label,error=error))
 # Execute the unchanged actual outer close up to its archive boundary with RAM metadata.
 original_close=ast.get_source_segment(reader._composed_source,definition(reader._composed_source,'close'));ns=dict(vars(reader));exec(compile(original_close,'<independent_MC_prearchive_C0_gate>','exec'),ns)
 phase=[]
 def archive_stop(*args):phase.append('archive');raise ValueError('independent_source_only_archive_sentinel')
 class CloseMeta(RAMMeta):
  def __init__(self,receipt):super().__init__();self.receipt=receipt
  def pinned(self,ref):
   for pinref,value in ((wrapper.GPU_AP,plan),(wrapper.GPU_MF,manifest),(wrapper.GPU_SOURCE_ADMISSION,admission),(wrapper.ROOT_SOURCE,root),(wrapper.ROOT_HELPER,'')):
    if ref==pinref:return deepcopy(value)
   return super().pinned(ref)
  def read(self,path,expected=None):
   if Path(path)==reader.JOB/'receipt.json':return deepcopy(self.receipt)
   return super().read(path,expected)
 good=dict(exit_code=0,reason='completed',timed_out=False,resource_violation=False)
 error=rejects(lambda:ns['close'](None,None,archive_stop,None,None,CloseMeta(good),contract));assert phase==['archive'] and error['message']=='independent_source_only_archive_sentinel'
 for name,value in (('exit_code',1),('reason','failed'),('timed_out',True),('resource_violation',True)):
  phase.clear();bad={**good,name:value};error=rejects(lambda:ns['close'](None,None,archive_stop,None,None,CloseMeta(bad),contract));assert not phase;negatives.append(dict(name='failed_C0_'+name,error=error,archive_calls=0))
 # Independently exercise the added pre-read aggregate guard without opening a file.
 opened=[]
 class StatPath:
  def __init__(self,p):self.p=str(p)
  def resolve(self):return self
  def stat(self):return SimpleNamespace(st_size=2)
  def __str__(self):return self.p
 def original_read(*args):opened.append(True);raise AssertionError('Read should be rejected by pre-stat budget')
 read=runtime.Metadata.read;cells=[]
 def cell(value):return (lambda:value).__closure__[0]
 for name,c in zip(read.__code__.co_freevars,read.__closure__ or ()):
  cells.append(cell(original_read if name=='original_read' else c.cell_contents))
 bounded_read=FunctionType(read.__code__,{**read.__globals__,'Path':StatPath},read.__name__,read.__defaults__,tuple(cells))
 budget=SimpleNamespace(values={},bytes=reader.COST['metadata_source_bytes']-reader._provider_bytes-1,source_bytes=0)
 error=rejects(lambda:bounded_read(budget,'/synthetic/only.json'));assert not opened;negatives.append(dict(name='aggregate_metadata_limit_before_read',error=error,byte_reads=0))
 fixture=H/'sft31-current-hardware-aware-placement-current-resume-20261011-reader-proof-v1.py';raw=fixture.read_bytes();assert hashlib.sha256(raw).hexdigest()=='648b5b921115645666eaf36ed2e7a2476de3c914e8019e13038cc83274b06678'
 physical_source=ast.get_source_segment(raw.decode(),definition(raw.decode(),'physical_entry'));scope=dict(globals());exec(compile(physical_source,'<independent_physical_MC_entry_reused_fixture>','exec'),scope)
 physical=scope['physical_entry'](wrapper,reader,provider,contract)
 argv=sys.argv
 try:
  sys.argv=['source_only'];buffer=io.StringIO()
  with contextlib.redirect_stdout(buffer):exec(compile((H/(P+'reader-v1.py')).read_bytes(),'physical_MC_default_off','exec'),dict(__name__='__main__',__file__=str(H/(P+'reader-v1.py'))))
  assert json.loads(buffer.getvalue())==dict(default_off=True,payload_bytes=0,GPU_calls=0)
 finally:sys.argv=argv
 counts=reader.training_counts(6);assert counts==prepared['expected_counts'] and counts['private_VJPs']==4900 and counts['raw_gathers']==827 and counts['async_gathers']==413
 assert reader.COST==prepared['future_cost'] and reader.COST['finite_payload_bytes']==351104240 and reader.COST['source_archive_bytes']==128<<20 and reader.COST['metadata_source_bytes']==32<<20 and reader.COST['source_meta_bytes']==160<<20
 assert '_root_review_contract(review,meta)' in reader._composed_source and '_source_admission_gate(meta,review,plan,manifest,root_source)' in reader._composed_source
 assert not any(n in sys.modules for n in ('torch','triton','numpy','safetensors','transformers','pynvml'))
 reviewed={**{p:r['sha256'] for p,r in assets.items()},**{p:pin(p)['sha256'] for p in reads if p.endswith('.py')}}
 gates=dict(exact_frozen_reader_packet_pins=True,real_ReadyV4_canonical_TPv5_composition_and_inverse=True,original_c1f300_and_protected_original_assignment=True,current_AP611_MF612_full_provider_source_bindings=True,complete12_root_keys_and6_pins_before_actual_phase=True,ten_current_provider_omissions_reject=True,failed_C0_rejected_before_archive=True,aggregate_metadata_budget_rejects_before_read=True,physical_entry_complete_review_guard_and_default_off=True,original_rank_state_and_counts_unchanged=True,finite_body_exact_single_pass_and_export_evidence_reused=True,exact_source_metadata_finite_report_budget=True,no_actual_artifacts_or_framework_GPU_reads=True)
 result=dict(schema='independent_matching_control_original6_reader_source_review_v1',source_review_passed=True,passed=True,blockers=[],gates=gates,reviewed_source_sha256=reviewed,packet_pins=assets,PREP=wrapper.PREP,GPU_AP=wrapper.GPU_AP,GPU_MF=wrapper.GPU_MF,GPU_source_admission=wrapper.GPU_SOURCE_ADMISSION,root_source_review=wrapper.ROOT_SOURCE,negative_controls=negatives,physical_entry=physical,unchanged_finite_source_sha256=hashlib.sha256(finite.encode()).hexdigest(),reused_export_controls=prepared['export_controls'],reused_source_preparation=assets[str(H/(P+'reader-proof-v1.json'))],future_cost=reader.COST,
  scope='Independent review of the sibling reader, not of the MC worker/helper authored by this reviewer. Exact current composition and new metadata/identity/C0/pre-read gates execute with strict source-plan/RAM descriptors; physical CLI stops before source/archive/runtime/payload. Unchanged finite/export controls are pinned and reused without another payload fixture. No actual job/archive/runtime/state/tensor/trace read, qualification, source admission or dispatch.',actual_job_archive_runtime_state_tensor_trace_bytes=0,actual_finite_passes=0,framework_imports=0,GPU_calls=0,all_qualification_held=True,actual_readout_held=True,resources=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_cap_bytes=512<<20,wall_cap_seconds=60,source_metadata_bytes=sum(reads.values()),source_metadata_cap=32<<20,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),utc=datetime.now(timezone.utc).isoformat())
 assert not OUTPUT.exists() and not GUIDE.exists();OUTPUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 GUIDE.write_text('Matching-control reader independent source review PASS.\n\nExact frozen sibling reader/current ReadyV4 and canonical TPv5 composition preserves original c1f300 assignment/objective/rank state, all six UUIDs and six-update counts. Complete12 root keys, six exact provider identities, all609 source bindings and every mandatory provider are enforced. Focused controls reject failed C0 before archive and an aggregate metadata overflow before any byte read. Physical current CLI reaches the complete review gate and stops before actual closure; default-off entry performs no phase.\n\nThe single-pass Adam6 finite body is byte-identical; prior finite/export failure controls are reused by exact pin. Future limits remain source/archive128MiB, metadata32MiB/aggregate160MiB, one351104240-byte finite pass, tiny gate32KiB then report2MiB. Root permit/current source/archive/runtime/lease/descriptor/finite evidence and matched accounting remain required. This review accessed no actual jobs, archives, runtime/state/tensor/trace payloads, frameworks or GPUs and promotes no quality or performance.\n')
 for path in (Path(__file__),OUTPUT,GUIDE):path.chmod(0o444)
 print(json.dumps(dict(passed=True,gates=len(gates),negatives=len(negatives),pins=[pin(p) for p in (Path(__file__),OUTPUT,GUIDE)],resources=result['resources'])))
if __name__=='__main__':main()
