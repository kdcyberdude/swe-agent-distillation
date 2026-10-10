"""Thin-parent wrapper composition; old real Linux flock evidence is reused."""
import ast,builtins,contextlib,copy,hashlib,io,json,os,resource,signal,sys,time,types
from pathlib import Path,PurePosixPath
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
P='grpo31-private-startup-parent-independent-resume-20261011-';R='grpo31-root-bounded-startup-resume-20261011-';E='grpo31-private-startup-entry-recovery-resume-20261011-'
OUT=H/(P+'lock-composition-v2.json');MD=H/(P+'lock-composition-v2.md')
def require(ok,message):
 if not ok:raise ValueError(message)
def main():
 began=time.monotonic();require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'CPU44/math1/empty CUDA')
 resource.setrlimit(resource.RLIMIT_AS,(1<<30,)*2);signal.alarm(120);sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/'+P+'lock-v2'
 reads={};allowedjson={H/(P+'lock-composition-v1.json'),H/'grpo31-private-startup-entry-recovery-independent-resume-20261011-review-v1.json'}
 def audit(event,args):
  if event=='import':require(str(args[0]).split('.')[0] not in ('torch','triton','vllm','numpy','transformers','safetensors'),'No framework')
  if event in ('subprocess.Popen','os.system','socket.connect'):raise ValueError('No real services/process/locks')
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=Path(os.fsdecode(args[0])).absolute();mode,flags=args[1:3];writing=isinstance(mode,str) and any(c in mode for c in 'wax+') or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing:require(path in (OUT,MD),'Only owned review outputs');return
  if path.is_relative_to(ROOT):
   require(path in allowedjson or path.is_relative_to(H) and path.suffix=='.py' or path==ROOT/'grpo_workstation_lab/orchestration/lease_run.py','Frozen source only')
   size=path.stat().st_size;require(size<=2<<20,'Single2MiB');reads[str(path)]=reads.get(str(path),0)+size;require(sum(reads.values())<=32<<20,'Source/meta32MiB')
  else:require(not str(path).startswith(('/proc/','/dev/')),'No live descriptor/device read')
 sys.addaudithook(audit)
 def ref(path):
  raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
 def load(path):
  m=types.ModuleType('_independent_wrapper');m.__file__=str(path);exec(compile(path.read_bytes(),str(path),'exec'),vars(m));return m
 path=H/(R+'queue-wrapper-v2.py');pin=ref(path);require(pin['bytes']==5937 and pin['sha256']=='65ee7749caf91324c717375cf21d9a621b81882f9f734338c63dfa5ea3dc6e59' and path.stat().st_mode&0o222==0,'Exact frozen wrapperV2')
 oldpath=H/(R+'queue-wrapper-v1.py');old=oldpath.read_text();new=path.read_text()
 seams=[("PARENT = HERE / 'grpo31-private-startup-parent-resume-20261011-parent-v1.py'","PARENT = HERE / '"+E+"parent-v1.py'"),('e3376105e889515fc91da94d9d8a65cea434eded9d33289ac961ea94f23d9c4e','a8453aea145afe2801f753ea9421eea682c046445416302dd35694258bfdd56a'),
 ("    exec(compile(private_run_tree(raw), str(PARENT) + ':private_queue_lock_object', 'exec'), module.__dict__)","    exec(compile(raw, str(PARENT), 'exec'), module.__dict__)\n    repaired = private_run_tree(module._compiled.encode())\n    run_function = next(n for n in repaired.body if isinstance(n, ast.FunctionDef) and n.name == 'run')\n    exec(compile(ast.fix_missing_locations(ast.Module(body=[run_function], type_ignores=[])),\n        str(PARENT) + ':private_queue_lock_object', 'exec'), module.__dict__)")]
 inverse=new
 for before,after in reversed(seams):require(inverse.count(after)==1,'One declared wrapper seam');inverse=inverse.replace(after,before)
 require(inverse==old,'Whole wrapper inverse only three integration seams')
 prior_ref=ref(H/(P+'lock-composition-v1.json'));prior=json.loads(Path(prior_ref['path']).read_bytes());require(prior['source_review_passed'] is True and prior['exact_parent_AST_inverse'] is True,'Reuse prior real private flock/lifecycle evidence')
 entry_ref=ref(H/'grpo31-private-startup-entry-recovery-independent-resume-20261011-review-v1.json');entry=json.loads(Path(entry_ref['path']).read_bytes());require(entry['source_review_passed'] is True,'Exact independently closed repaired entry source')
 wrapper=load(path);parent=load(wrapper.PARENT);require(parent._inverse==parent._original,'Thin parent exact inverse')
 raw_run=next(n for n in ast.parse(parent._compiled).body if isinstance(n,ast.FunctionDef) and n.name=='run');patched=wrapper.private_run_tree(parent._compiled.encode());run=next(n for n in patched.body if isinstance(n,ast.FunctionDef) and n.name=='run')
 index=next(i for i,n in enumerate(run.body) if ast.unparse(n)=='lease.LOCK = _root_borrowed_lock');back=copy.deepcopy(run);back.body.pop(index);require(ast.dump(back,include_attributes=False)==ast.dump(raw_run,include_attributes=False),'Only one actual run assignment')
 originalexec=builtins.exec;negatives=[];positives=[]
 def physical(mode='positive'):
  m=load(path);events=[];plan=dict(root_authorized_once=True,queue_lab_EX_handoff_admitted=True,queue_lock_composition_review={'path':'/RAM/review'},child_CPU_affinity=list(range(32,40)),parent_CPU_affinity=47)
  review=dict(source_review_passed=True,reviewed_source_sha256={str(path.relative_to(ROOT)):pin['sha256']})
  if mode=='root_off':plan['root_authorized_once']=False
  if mode=='handoff_off':plan['queue_lab_EX_handoff_admitted']=False
  if mode=='review_off':review['source_review_passed']=False
  if mode=='missing_wrapper':review['reviewed_source_sha256']={}
  if mode=='wrong_parent_SHA':m.PARENT_SHA='0'*64
  class RAMPath(PurePosixPath):
   def stat(self):return types.SimpleNamespace(st_size=1)
   def read_bytes(self):return Path(str(self)).read_bytes()
   def read_text(self):require(str(self).startswith('/proc/self/fdinfo/'),'Only RAM fdinfo');return 'FLOCK  ADVISORY  WRITE'
  m.Path=RAMPath;m.read_ref=lambda r:plan if r['path']=='/RAM/permit' else review
  m.inherited=lambda p,kind:(events.append(('inherited',str(p),kind)) or (100 if kind=='READ' else 101))
  def flock(fd,flags):
   events.append(('flock',fd,flags));require(fd==100 and flags==m.fcntl.LOCK_EX|m.fcntl.LOCK_NB,'Exact inherited lab conversion')
   if mode=='conflict':raise BlockingIOError('RAM competing SH holder')
  m.fcntl=types.SimpleNamespace(LOCK_EX=2,LOCK_NB=4,flock=flock)
  m.os=types.SimpleNamespace(sched_getaffinity=lambda _:set(plan['child_CPU_affinity']+[47]) if mode!='wrong_CPU' else {47},sched_setaffinity=lambda pid,cpus:events.append(('affinity',pid,sorted(cpus))),environ={})
  m.resource=types.SimpleNamespace(RLIMIT_AS=resource.RLIMIT_AS,setrlimit=lambda key,value:require(value==(1<<30,)*2,'Original parent1GiB'))
  def execution(code,namespace,local=None):
   originalexec(code,namespace,local)
   if code.co_filename.endswith(':private_queue_lock_object'):
    actual=namespace['run'];require(actual.__globals__ is namespace and namespace['PREPARATION']==H/(E+'parent-preparation-v1.json'),'Patched run retains same current globals/PREP')
    authority=namespace['authority']();require(authority.ASSEMBLY==H/(E+'assembly-v1.py') and authority.ASSEMBLY_SHA=='f3c3674706f0a3bc047bf1fc319652bb409560fe07b3e58630f8292e39bf52b6','Thin authority override preserved after patch')
    def stop(ref):
     # Execute the exact contiguous actual-run lease construction statements.
     start=next(i for i,n in enumerate(run.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='lease' for t in n.targets))
     fragment=ast.Module(body=copy.deepcopy(run.body[start:start+4]),type_ignores=[])
     ns=dict(namespace);ns['a']=authority;ns['plan']=plan
     originalexec(compile(ast.fix_missing_locations(fragment),'<actual_run_lease_construction>','exec'),ns)
     require(ns['lease'].LOCK is namespace['_root_borrowed_lock'] and ns['lease'].LOCK.descriptor==100,'Actual run lease uses same-description BorrowedLock')
     events.append(('actual_run_lease_construction',True));return dict(source_composition_passed=True)
    namespace['run']=stop
  m.exec=execution;argv=sys.argv[:];sys.argv=[str(path),'--execute','--permit','/RAM/permit','--permit-sha','1'*64]
  try:
   with contextlib.redirect_stdout(io.StringIO()):m.main()
  finally:sys.argv=argv
  return events
 positives=physical()
 for name in ('root_off','handoff_off','review_off','missing_wrapper','wrong_parent_SHA','wrong_CPU','conflict'):
  try:physical(name)
  except (ValueError,KeyError,BlockingIOError) as error:negatives.append(dict(name=name,error=str(error)))
  else:raise ValueError('Invalid wrapper input accepted '+name)
 argv=sys.argv[:];sys.argv=[str(path)]
 try:
  with contextlib.redirect_stdout(io.StringIO()) as capture:exec(compile(path.read_bytes(),str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
 finally:sys.argv=argv
 require(json.loads(capture.getvalue())['GPU_service_queue_actions']==0,'Physical defaultoff')
 mapping={**entry['reviewed_source_sha256'],str(path.relative_to(ROOT)):pin['sha256']}
 report=dict(schema='grpo31_private_queue_thin_parent_lock_composition_independent_v2',source_review_passed=True,passed=True,blockers=[],reviewed_source_sha256=mapping,wrapper=pin,reused_original_lock_review=prior_ref,reused_entry_recovery_review=entry_ref,gates=dict(exact_three_seam_whole_wrapper_inverse=True,all_BorrowedLock_inherited_and_EX_conversion_bodies_unchanged=True,physical_wrapper_main_RAM_descriptors_loads_actual_thin_parent=True,actual_compiled_run_injected_into_same_module_globals=True,current_authority_and_PREP_preserved_after_run_patch=True,actual_source_run_lease_statements_bind_exact_BorrowedLock=True,physical_default_off_and_root_input_conflict_negatives=True),positive=positives,negative_controls=negatives,scope='Actual wrapper main uses RAM permit/FD/affinity/flock/resource descriptors. Thin-parent and run code load/compile are real. Parent invocation sentinel executes exact actual-run lease-construction statements; preceding full parent runtime preflight is not rerun. Real private Linux flock and original launch/terminal cleanup are unchanged and reused from pinned V1.',actual_service_GPU_queue_lease_actions=0,actual_model_header_library_archive_trace_payload_bytes=0,dispatch_allowed=False,qualification_promoted=False,resources=dict(CPU=44,RAM_cap_bytes=1<<30,wall_cap_seconds=120,source_metadata_cap_bytes=32<<20,source_metadata_bytes=sum(reads.values()),wall_seconds=time.monotonic()-began,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 require(not OUT.exists() and not MD.exists(),'New owned files only');OUT.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
 MD.write_text('Queue wrapper V2 source composition PASS. Exactly three source seams select the repaired parent and load its thin module before extracting only run from its verified compiled source. The extracted run uses the same globals, current parent PREP and successor authority override. Its exact lease-construction statements install BorrowedLock on the inherited lab descriptor.\n\nPhysical wrapper main ran under RAM permit/FD/affinity/flock/resource descriptors to the parent sentinel; seven root-input/hash/CPU/conversion negatives and physical default-off pass. Original inherited-FD validation, nonblocking SH-to-EX conversion, retained GPU EX, BorrowedLock duplication and lifecycle bodies are unchanged. Their real private Linux flock and original launch/cleanup evidence is reused from the pinned V1 review. No live locks, services, queue, GPU or model/header/library payload were used. Actual fresh root authority/sealing/resource/lease checks and startup remain held.\n')
 print(json.dumps(dict(passed=True,negatives=len(negatives),seconds=report['resources']['wall_seconds'],source_bytes=sum(reads.values()))))
if __name__=='__main__':main()
