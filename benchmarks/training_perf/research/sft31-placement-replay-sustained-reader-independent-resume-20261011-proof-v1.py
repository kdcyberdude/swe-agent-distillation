"""Independent actual-N reader source review with real root admission metadata."""
import ast,builtins,contextlib,hashlib,importlib.machinery,io,json,os,resource,sys,tempfile,time
from copy import deepcopy
from pathlib import Path
from types import ModuleType,FunctionType
H=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research');ROOT=H.parents[2]
P='sft31-placement-replay-sustained-reader-independent-resume-20261011-';R='sft31-placement-replay-sustained-reader-resume-20261011-';S='sft31-current-placement-replay-sustained-resume-20261011-'
OUTPUT=H/(P+'review-v1.json');MD=H/(P+'review-v1.md')
EXPECTED={'reader-v1.py':'1800487a18a2fc375c84c4b5a958217faa2754b06ef1cf6e7b790141ea13562f','reader-proof-v1.py':'e4cb7c923152f485a221e08e6fe391a8929d78ba04f412b8b156d95217d9dbe9','reader-proof-v1.json':'f3dfbf064d938192644c2ffe1f575d37b95d9d7665619ad57b5d082640c6d40c','preparation-v1.json':'d546210f1f4930179c784161f7a6bc6a85182bc238eeeb4eff7d96d6e8a5bb02','guide-v1.md':'f3dc4fb8a1f00184e9b5a6b86ad9c21ac0606b123a98a0c6c4cb609f2084348a'}
ACTUAL={'root-actual-admission-v1.json':'2ddd635328f06453066d94aabedea75855528e26ab5ae699316ded5974aef78d','root-source-review-v1.json':'554e52af49853b176367db881851f760ff57f90e935e5715b9ebf5eb46d3af96','admitted-sustained-v1.json':'a104af62fd82664e770ad588380c2123e90143ad6bfdc480c000950048a82fc8','queue-manifest-sustained-v1.json':'133793dee21866c0d3330a27817bb920bfdde605e708d54e79b0b1d4a6b43434','root-integration-prerequisite-v1.json':'632db72cb008958912776084e8056e3fefe27a954b66213dae2d3cf94befd565'}
def require(value,message):
 if not value:raise ValueError(message)
def load(path,name):
 value=ModuleType(name);value.__file__=str(path);exec(compile(path.read_bytes(),str(path),'exec'),vars(value));return value
def ref(path):
 raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def main():
 began=time.monotonic();require(os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'CPU43/math1')
 resource.setrlimit(resource.RLIMIT_AS,(4<<30,)*2);resource.setrlimit(resource.RLIMIT_CPU,(115,115));sys.dont_write_bytecode=True;tempfile.tempdir='/tmp'
 cache={};reads={};temps=[];real_bytes=Path.read_bytes;real_text=Path.read_text;oldtemp=tempfile.TemporaryDirectory
 class Temporary(oldtemp):
  def __enter__(self):name=super().__enter__();temps.append(Path(name).resolve());return name
 tempfile.TemporaryDirectory=Temporary
 def cached_bytes(path):
  p=path.resolve()
  if not p.is_relative_to(H):return real_bytes(path)
  st=p.stat();identity=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
  if str(p) not in cache:cache[str(p)]=(identity,real_bytes(p))
  previous,raw=cache[str(p)];require(previous==identity,'Stable source identity');return raw
 def cached_text(path,encoding=None,errors=None):return cached_bytes(path).decode(encoding or 'utf8',errors or 'strict')
 actual_paths={str(H/(S+name)) for name in ACTUAL}
 def audit(event,args):
  if event=='import':require(str(args[0]).split('.')[0] not in ('torch','triton','numpy','transformers','safetensors','vllm','pynvml'),'No framework')
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  p=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3];writing=isinstance(mode,str) and any(c in mode for c in 'wax+') or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing:require(p in (OUTPUT,MD) or any(p.is_relative_to(t) for t in temps),'No reserved actual output write');return
  if any(p.is_relative_to(t) for t in temps) or not p.is_relative_to(ROOT) or not p.is_file():return
  require(p.is_relative_to(H) and p.suffix in ('.py','.json','.md'),'Only source/metadata')
  require(str(p) in actual_paths or not any(s in p.name for s in ('reader-source-closure','reader-runtime-closure','reader-finite','learner-runtime','learner-finite','closed-observation','root-review-','source-closure-','runtime-closure-','finite-closure-','finite-gate-')),'Actual artifacts forbidden')
  require(p.stat().st_size<=2<<20,'Single source/metadata2MiB');reads[str(p)]=reads.get(str(p),0)+p.stat().st_size;require(sum(reads.values())<=64<<20,'Total source/metadata64MiB')
 sys.addaudithook(audit);Path.read_bytes,Path.read_text=cached_bytes,cached_text
 oldcode=importlib.machinery.SourceFileLoader.get_code
 importlib.machinery.SourceFileLoader.get_code=lambda loader,name:compile(Path(loader.path).read_bytes(),loader.path,'exec')
 packet={}
 for suffix,digest in EXPECTED.items():
  pin=ref(H/(R+suffix));require(pin['sha256']==digest,'Exact reader packet '+suffix);packet[suffix]=pin
 author=json.loads((H/(R+'reader-proof-v1.json')).read_bytes());require(author['passed'] is True,'Retained author proof')
 actual={};actual_pins={}
 for suffix,digest in ACTUAL.items():
  path=H/(S+suffix);pin=ref(path);require(pin['sha256']==digest,'Exact actual root metadata '+suffix);actual_pins[suffix]=pin;actual[suffix]=json.loads(path.read_bytes())
 wrapper=load(H/(R+'reader-v1.py'),'independent_actualN_wrapper');reader,provider=wrapper.load();fixture=load(H/(R+'reader-proof-v1.py'),'independent_actualN_fixture_definitions')
 captured={};real_compile=reader.compile
 def capture(source,filename,mode,**kwargs):
  if filename.endswith(':whole_Adam6_finite_inverse') or filename.endswith(':whole_P2_Adam6_ledger_inverse'):captured[filename.rsplit(':',1)[-1]]=source
  return real_compile(source,filename,mode,**kwargs)
 reader.compile=capture;runtime,helpers,source_close,controller,worker=reader.bind()
 for name,key in [('whole_Adam6_finite_inverse','finite_sha256'),('whole_P2_Adam6_ledger_inverse','P2_sha256')]:require(hashlib.sha256(captured[name].encode()).hexdigest()==author['gates']['canonical_dynamic_P2_finite_source'][key],'Actual unchanged canonical dynamic parser/one-finite source')
 plan=actual['admitted-sustained-v1.json'];manifest=actual['queue-manifest-sustained-v1.json'];root=actual['root-source-review-v1.json'];admission=actual['root-actual-admission-v1.json'];screen=actual['root-integration-prerequisite-v1.json']
 prep=json.loads(Path(wrapper.PREP['path']).read_bytes());prior=json.loads(Path(wrapper.PRIOR_PREP['path']).read_bytes())
 require(ref(Path(wrapper.PREP['path']))==wrapper.PREP and ref(Path(wrapper.ROOT_HELPER['path']))==wrapper.ROOT_HELPER,'Current PREP/final helper source')
 require(admission['schema']=='root_fixed_placement_replay_sustained_CPU_admission_v1' and admission['passed'] is True and admission['AP']==actual_pins['admitted-sustained-v1.json'] and admission['MF']==actual_pins['queue-manifest-sustained-v1.json'] and admission['review']==actual_pins['root-source-review-v1.json'] and admission['integration_prerequisite']==actual_pins['root-integration-prerequisite-v1.json'],'Actual admission receipt joins')
 require(root['source_review_passed'] is True and root['all_qualification_held'] is True and root['admission_helper']==wrapper.ROOT_HELPER and root['integration_prerequisite']==admission['integration_prerequisite'],'Actual root source/proof/helper schema')
 review=dict(GPU_AP=admission['AP'],GPU_MF=admission['MF'],GPU_source_admission=actual_pins['root-actual-admission-v1.json'],source_review_passed=True,root_authorized_after_C0=True,leases_released=True,cost=wrapper.COST,job_label=wrapper.JOB_LABEL,reader=packet['reader-v1.py'],lease_provider=wrapper.LEASE,state_descriptor_provider=wrapper.STATE,root_admission_helper=wrapper.ROOT_HELPER,placement_prerequisites=prep['placement_prerequisites'],gate_up_cache_prerequisites=prep['gate_up_cache_prerequisites'],integration_prerequisite=admission['integration_prerequisite'])
 class Metadata:
  def __init__(self):self.calls=[]
  def pinned(self,pin):
   self.calls.append(pin['path'])
   if pin==wrapper.PREP:return prep
   for name,expected in actual_pins.items():
    if pin==expected:return actual[name]
   require(pin in (wrapper.LEASE,wrapper.STATE,wrapper.ROOT_HELPER),'Only declared exact source collaborator');require(ref(Path(pin['path']))==pin,'Actual source provider pin');return {}
  def read(self,path,expected=None):require(str(path)==wrapper.PRIOR_PREP['path'] and expected['sha256']==wrapper.PRIOR_PREP['sha256'],'Exact source ancestor');return prior
 wrapper.root_review_contract(review,Metadata());wrapper.source_admission_gate(Metadata(),review,plan,manifest,root,reader)
 negatives=[]
 def reject(name,call):
  try:call()
  except (ValueError,KeyError,AssertionError,TypeError):negatives.append(name);return
  raise ValueError('Invalid reader evidence accepted: '+name)
 for key in sorted(wrapper.REQUIRED_KEYS):
  m=Metadata();reject('Missing upfront '+key,lambda key=key,m=m:wrapper.root_review_contract({k:v for k,v in review.items() if k!=key},m));require(not m.calls,'Missing keys reject before metadata')
 for key,value in [('mode','integration'),('actual_productive_updates_required',6),('actual_productive_updates_max',513),('productive_seconds_required_min',599),('source_files',671)]:
  old=admission[key];admission[key]=value;reject('Actual admission '+key,lambda:wrapper.source_admission_gate(Metadata(),review,plan,manifest,root,reader));admission[key]=old
 for key,value in [('passed',False),('actual_productive_updates',5),('actual_original_batch_indices',[0]),('finite_state_and_terminal_passed',False),('executed_training_source_sha256','0'*64)]:
  old=screen[key];screen[key]=value;reject('Actual original-six prerequisite '+key,lambda:wrapper.source_admission_gate(Metadata(),review,plan,manifest,root,reader));screen[key]=old
 source_worker=load(H/(S+'worker-v1.py'),'independent_exact_training_provider_definitions')
 mandatory=[str(path) for path in (source_worker.ENTRY,H/(S+'controller-v1.py'),source_worker.INSTALLER,source_worker.CENTERED,H/(source_worker.GF+'candidate-v1.py'),source_worker.BINDING,source_worker.OWNER,H/(source_worker.TP+'worker-v3.py'),H/(source_worker.TP+'installer-v1.py'),H/(source_worker.TP+'candidate-v1.py'))]
 for path in mandatory:
  old=root['reviewed_source_sha256'].pop(path);reject('Published mandatory provider '+path,lambda:wrapper.source_admission_gate(Metadata(),review,plan,manifest,root,reader));root['reviewed_source_sha256'][path]=old
 for key in ('original_corpus','checkpoint_identity','sustained_runtime'):
  old=prep[key];prep[key]={};reject('Protected '+key,lambda:wrapper.prepared_workload(Metadata(),reader));prep[key]=old
 with tempfile.TemporaryDirectory(prefix=P+'source-') as directory:
  fixture.TEMP=Path(directory)
  trajectories=fixture.trajectories(wrapper,reader,runtime,worker,controller,prep)
  clock=fixture.clock_and_budgets(wrapper,reader,runtime,prep);restoration=fixture.restoration(reader)
  scalar=fixture.scalar_checks(wrapper,reader,helpers)
  with contextlib.redirect_stdout(io.StringIO()):exports=fixture.export_checks(wrapper,reader,provider)
  physical=fixture.physical(wrapper,reader,review)
 require(trajectories['corrupt_rows_rejected']==144,'All6 cyclic varying lengths/order at4N')
 require(clock['top_level_loop_clocks_not_required'] is True and clock['metadata_provider_and_aggregate_reject_before_read'] is True,'Nested common board interval and actual metadata caps')
 require(physical['physical_defaultoff'] is True and restoration['late_failure_propagated'] is True,'Defaultoff/private restoration')
 require(all(s in reader._composed_source for s in ('_actual_updates','actual_productive_updates=N','all1320_Adam_step_scalars_exactly_actualN')),'ActualN finite exact scalar binding')
 require("initials==[r['initial_adapter_sha256'] for r in prior_result['per_rank']]" in reader._placement_runtime_source,'Original rank-specific seed/shard mapping')
 close=fixture.definition(reader._composed_source,'close');guard=next(n for n in close.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and any(isinstance(x,ast.Constant) and x.value=='Actual successful C0 before current/archive phase' for x in n.value.args))
 code=compile(ast.Module(body=[guard],type_ignores=[]),'<independent_before_archive_C0_guard>','exec');reject('Actual unsuccessful C0 before archive',lambda:exec(code,dict(receipt={'exit_code':1},require=wrapper.require)))
 require(not any(k in sys.modules for k in ('torch','triton','numpy','transformers','safetensors','vllm','pynvml')),'No framework imported')
 gates=dict(exact_five_reader_pins=True,actual_five_root_metadata_pins_schemas_and_joins=True,actual_admission_and_prerequisite_dicts_used_in_positive_gate=True,complete15_root_keys_prephase_and_ten_provider_negatives=True,protected_sustained_objective_and_real_source_registry=True,actual_compiled_cyclic_trajectory_selected_lengths_N1_N6_N73_N512=True,common_nested_board_energy_interval_and_before_read_caps=True,dynamic_counts_epochs_retirement_and_fill_contracts=True,unchanged_canonical_P2_and_single_finite_body_sha=True,one_dynamic_AdamN_pass_tiny_gate_before_bulky_export=True,defaultoff_absolute_entry_C0_guard_and_output_isolation=True,private_callbacks_restored_after_late_failure=True,rank_specific_initial_shard_map_and_all_qualifications_held=True)
 report=dict(schema='placement_replay_sustained_actualN_reader_independent_review_v1',passed=True,source_review_passed=True,blockers=[],gates=gates,packet_pins=packet,actual_root_metadata_pins=actual_pins,reviewed_source_sha256={pin['path']:pin['sha256'] for pin in packet.values()},negative_controls=negatives,trajectory_controls=trajectories,clock_budget_controls=clock,scalar_finite_controls=scalar,tiny_export_controls=exports,physical_controls=physical,restoration_controls=restoration,
  actual_ROOT_source_admission_verified=True,actual_sustained_job_or_archive_or_finite_executed=False,future_root_permit_scope='Actual AP/MF/source-review/source-admission/original-six prerequisite dictionaries; C0-success/lease-release/cost authorization for the future sustained readout are explicit RAM descriptors, not a current runtime permit.',
  source_archive_closure_scope='Unchanged source/archive closure implementation remains pinned; source/runtime phases require actual successful C0, root permit and current source/archive equality before any finite scan. No archive payload was opened in this review.',reused_author_proof=packet['reader-proof-v1.json'],framework_imports=0,GPU_calls=0,tensor_payload_reads=0,archive_payload_reads=0,trace_payload_reads=0,dispatch_allowed=False,qualification={k:False for k in ('fit','numerical','pilot','broader_quality','training_quality','sustained_MFU','controlled_gain','time_to_equivalent_quality')},remaining_holds=['Root sustained GPU resource/lease/queue admission and successful C0','Separately authorized actual source/archive/runtime closure followed by exactly one351104240B terminal/state finite pass','Current common interval energy coverage/weighted actual usefulMFU','All numerical/quality/controlled gain/600s qualification'],resources=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_cap_bytes=4<<30,wall_cap_seconds=120,source_metadata_cap_bytes=64<<20,single_cap_bytes=2<<20,actual_filesystem_source_metadata_bytes=sum(reads.values()),actual_root_metadata_bytes=sum(pin['bytes'] for pin in actual_pins.values()),wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
 Path.read_bytes,Path.read_text=real_bytes,real_text;tempfile.TemporaryDirectory=oldtemp;importlib.machinery.SourceFileLoader.get_code=oldcode
 require(not OUTPUT.exists() and not MD.exists(),'Append-only independent review');OUTPUT.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 MD.write_text('Sustained actualN reader independent review PASS. All five reader pins and all five actual current root metadata pins/schemas join exactly. The actual AP/MF/source review/admission/original-six prerequisite dictionaries pass the new reader gate; missing upfront keys, mandatory source providers, stale six-only admission/prerequisite and protected corpus/checkpoint/duration negatives reject. Actual compiled selected lengths and continuous trajectories pass N1/6/73/512 with144 row corruptions rejected. Nested board clocks, all6 energy coverage/sums, raw-route32MiB/result96MiB/metadata aggregate pre-read caps, dynamic epochs/Adam counts, tiny-first export, defaultoff/absolute entry/C0 guard and callback restoration pass. The canonical dynamic P2 and one-pass finite source hashes are unchanged from the retained source proof; no arithmetic or payload repass.\n\nOnly compact new actual root metadata was read. Future C0/lease-release/readout authorization is a declared RAM fixture. No sustained runtime/archives/state/trace/framework/GPU access or dispatch occurred. Actual source/archive/runtime/one-finite closure and all fit/numerical/quality/comparable/600s MFU claims remain held.\n')
 print(json.dumps(dict(passed=True,gates=len(gates),focused_negatives=len(negatives),resources=report['resources'])))
if __name__=='__main__':main()
