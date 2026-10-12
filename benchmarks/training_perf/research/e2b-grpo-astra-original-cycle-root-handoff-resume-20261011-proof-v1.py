import ast,builtins,hashlib,importlib.util,json,os,sys
from pathlib import Path
if sys.argv[1:] != ['--check']:
 print('DEFAULT_OFF: source-only nested binding proof requires --check');raise SystemExit(0)
sys.dont_write_bytecode=True
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here));sys.path.insert(0,str(here.parents[1]))
original_import=builtins.__import__
def guarded_import(name,*a,**k):
 if name.split('.')[0] in {'torch','vllm','transformers','numpy','safetensors'}:raise RuntimeError('FRAMEWORK_FORBIDDEN:'+name)
 return original_import(name,*a,**k)
builtins.__import__=guarded_import
reads=[]
def audit(event,args):
 if event in {'subprocess.Popen','os.system','socket.connect'}:raise RuntimeError('ACTION_FORBIDDEN:'+event)
 if event=='open' and isinstance(args[0],(str,bytes)):
  f=Path(os.fsdecode(args[0]));mode=args[1]
  if f.is_file() and str(here.parents[2]) in str(f):
   if f.suffix not in {'.py','.pyc','.json'} or (f.suffix=='.json' and f.stat().st_size>2**21):raise RuntimeError('PAYLOAD_FORBIDDEN:'+str(f))
   reads.append(str(f))
sys.addaudithook(audit)
f=here/'e2b-grpo-original-cycle-current-admission-prep-resume-20261011-helper-v1.py';spec=importlib.util.spec_from_file_location('review_helper',f);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
phase={'preparing':True,'calls':0}
class SourceBoundary(Exception):pass
def boundary(*a,**kw):
 phase['calls']+=1
 if not phase['preparing']:raise SourceBoundary('CURRENT_AUTHORITY_GATE_BEFORE_RAW_REFERENCES')
 return None,None
try:h.current_gate({})
except ValueError as error:assert 'Default off' in str(error)
else:raise AssertionError('Real initial gate default off failed')
h.current_gate=boundary
runtime=h.prepared(h.original_packet());ns=runtime.main.__globals__
assert ns['__file__']==str(f) and ns['LEARNER']==h.LEARNER
assert ns['owner'].packet_gate.__globals__['_tested_checkpoint']
assert ns['owner_evidence'].check_owners.__globals__['_verified_external']
import e2b_offpolicy_admission_v1 as admission
import e2b_offpolicy_learner_v1 as learner
import e2b_reboot_committed_admission_resume_20261008 as committed
assert committed.INSTALLED and learner.preflight is admission.preflight
assert learner.preflight.__globals__['_current_gate'] is boundary
phase['preparing']=False
try:learner.prepared().preflight({}, {})
except SourceBoundary:pass
else:raise AssertionError('Nested learner crossed current gate')
# The current helper's initial real gate remains default-off, tested separately;
# this source-only collaborator was used solely to materialize frozen callables.
assert not any(n.split('.')[0] in {'torch','numpy','vllm','safetensors','transformers'} for n in sys.modules)
reads.extend(str(Path(m.__file__).resolve()) for m in tuple(sys.modules.values()) if getattr(m,'__file__',None) and str(here) in str(m.__file__) and str(m.__file__).endswith('.py'))
sourcepins={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in set(reads) if p.endswith('.py')}
print(json.dumps({'passed':True,'source_review_passed':True,'full_registry_content_reviewed':False,'dispatch_allowed':False,'scope':'actual nested frozen prepared namespace and actual nested learner authority sentinel; no physical main/admission raw leaves','source_only_current_gate_collaborator':True,'gate_calls':phase['calls'],'parent_file_rebound':True,'learner_path_rebound':True,'actual_learner_preflight_rebound':True,'committed_sampler_installed':True,'owner_and_actor_packet_gates_rebound':True,'framework_imports':0,'payload_reads':0,'reviewed_source_sha256':sourcepins},indent=2))
