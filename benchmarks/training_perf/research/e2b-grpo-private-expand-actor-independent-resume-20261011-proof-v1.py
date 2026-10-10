"""Focused independent actor source/RAM review; never an actor/runtime permit."""
import ast, builtins, contextlib, copy, hashlib, io, json, os, resource, signal, sys, time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import FunctionType, ModuleType, SimpleNamespace as S
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
A='e2b-grpo-private-expand-actor-resume-20261011-';P='e2b-grpo-private-expand-actor-independent-resume-20261011-'
OUT=H/(P+'review-v1.json');READ_BYTES=0
ALLOWED_JSON={H/(A+'preparation-v1.json'),H/(A+'proof-v1.json'),H/'e2b-grpo-eight-request-resume-20261008-packet-v1.json'}
def audit(event,args):
 global READ_BYTES
 if event=='import':assert args[0].split('.')[0] not in ('torch','vllm','triton','numpy','transformers')
 if event in ('subprocess.Popen','os.system','socket.connect','socket.bind','os.posix_spawn'):raise AssertionError('No actual process/GPU/service/HTTP')
 if event!='open' or not isinstance(args[0],(str,bytes)):return
 path=Path(os.fsdecode(args[0])).absolute();mode=args[1] or '';flags=args[2]
 write=any(c in mode for c in 'wax+') or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
 if write:assert path==OUT,'All foreign/reserved writes blocked';return
 assert not str(path).startswith(('/proc/','/dev/nvidia')),'No actual runtime/device metadata'
 if path.is_relative_to(ROOT):
  assert not path.is_relative_to(ROOT/'models') and not path.is_relative_to(ROOT/'benchmarks/results')
  assert path.suffix=='.py' or path in ALLOWED_JSON,'Source/declared compact preparation only'
  size=path.stat().st_size;assert size<=2**21;READ_BYTES+=size;assert READ_BYTES<=32*2**20
def ref(path):
 raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def load(path):
 m=ModuleType('_independent_actor_source');m.__file__=str(path);exec(compile(path.read_bytes(),str(path),'exec'),vars(m));return m
def reject(fn):
 try:fn()
 except (ValueError,KeyError,AssertionError,RuntimeError):return
 raise AssertionError('Negative accepted')
def full_map_gate(worker,prep,pref,original,published):
 records={};source_calls=[]
 def put(name,row):
  raw=json.dumps(row,sort_keys=True).encode();path='/RAM/'+name+'.json';records[path]=raw
  return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
 original_ref=put('original',original);current=copy.deepcopy(original)
 current['graphics_session']=None
 for c in (current['checkpoint_identity'],current['actor']['checkpoint_identity']):c['stat'][0]=66307
 current_ref=put('current',current)
 actual_prep={**prep,'retained_original_packet':original_ref,'source_sha256':published}
 pref=put('preparation',actual_prep)
 # The exact production preparation pathname is retained in the source-map guard.
 records[str(worker.PREPARATION)]=records.pop(pref['path']);pref['path']=str(worker.PREPARATION)
 authority=dict(schema='e2b_private_expand_current_boot_root_authority_v1',root_authorized_once=True,source_review_passed=True,
  boot_id='synthetic-current-boot',source_preparation=pref,actor_packet=current_ref,graphics_session=None,
  current_checkpoint_and_adapter_authority_complete=True,current_GPU0_lease_and_owner_admission_complete=True,allowed_external_owners=[],
  checkpoint_identity=current['checkpoint_identity'],full_checkpoint_sha256=current['full_checkpoint_sha256'],
  adapter=dict(path=current['initial_adapter']['path'],sha256=current['identity']['adapter_sha256']),software_source_sha256=published)
 aref=put('authority',authority)
 plan=dict(schema='e2b_private_registered_expand_actor_pair_plan_v1',dispatch_admitted=True,default_off=False,arms=['native','candidate'],
  source_preparation=pref,gpus=[0],current_root_authority=aref,original_eight_request_packet=current_ref,graphics_session=None,
  allowed_external_owners=[],source_sha256={**published,str(worker.PREPARATION):pref['sha256']},**prep['retained_graph_plan'])
 class SourceDigest:
  def __init__(self,path):self.path=path
 class RAMPath(PurePosixPath):
  def resolve(self):return self
  def is_symlink(self):return False
  def stat(self):return S(st_size=len(records[str(self)]))
  def read_bytes(self):
   if str(self) in records:return records[str(self)]
   assert str(self) in published;source_calls.append(str(self));return SourceDigest(str(self))
  def read_text(self):assert str(self)=='/proc/sys/kernel/random/boot_id';return 'synthetic-current-boot'
 def sha(raw):
  if isinstance(raw,SourceDigest):return S(hexdigest=lambda:published[raw.path])
  return hashlib.sha256(raw)
 meta=FunctionType(worker.metadata.__code__,{**worker.metadata.__globals__,'Path':RAMPath})
 gate=FunctionType(worker.current_gate.__code__,{**worker.current_gate.__globals__,'Path':RAMPath,'metadata':meta,
  'hashlib':S(sha256=sha),'os':S(environ={'CUDA_VISIBLE_DEVICES':worker.UUID})})
 assert gate(plan,actual_prep,pref)=='synthetic-current-boot' and set(source_calls)==set(published)
 # SAME complete published map was fed to the gate. Declared source digests are
 # explicit metadata collaborators; no claim of fresh model/retained-artifact reads.
 for key in published:
  bad=copy.deepcopy(plan);bad['source_sha256'].pop(key);before=len(source_calls)
  reject(lambda b=bad:gate(b,actual_prep,pref));assert len(source_calls)==before
 negatives=0
 for key,value in [('schema','foreign'),('boot_id','historical'),('root_authorized_once',False),('source_review_passed',False),
   ('current_checkpoint_and_adapter_authority_complete',False),('current_GPU0_lease_and_owner_admission_complete',False),
   ('software_source_sha256',{}),('full_checkpoint_sha256','0'*64),('adapter',{}),('allowed_external_owners',[{}])]:
  bad=copy.deepcopy(authority);bad[key]=value;bp=copy.deepcopy(plan);bp['current_root_authority']=put('bad',bad)
  reject(lambda b=bp:gate(b,actual_prep,pref));negatives+=1
 return dict(actual_current_gate_bytecode=True,full_published_map_used=True,map_count=len(published),map_omissions_before_source_calls=len(published),
  authority_negatives=negatives,backend='SHA/size-checked serialized RAM metadata plus explicit declared source-digest collaborators',
  actual_model_current_owner_or_retained_job_reads=0)
def affinity_controls(worker):
 calls=[];records={};allocation=[40,41,44]
 class RAMPath(PurePosixPath):
  def resolve(self):return self
  def exists(self):return False
  def mkdir(self):pass
 raw=json.dumps({}).encode()
 class Preparation:
  def read_bytes(self):return raw
 plan=dict(budget={'same':'budget'},graph_configuration={'same':'graph'},pair_external_seconds=480)
 graph=S(BUDGET=plan['budget'],GRAPH_CONFIG=plan['graph_configuration'],write=lambda p,row:records.__setitem__(str(p),copy.deepcopy(row)),
  read=lambda p:{'status':'SINGLE_ARM_DECODE_GRAPH_PROBE_RETAINED'},sha=lambda p:'fixture-only')
 def case(fail):
  seen=[]
  def arm(g,p,path,output):
   seen.append(p['expand_arm']);calls.append(('arm',p['expand_arm']))
   if fail:raise RuntimeError('late synthetic arm failure')
   return 0
  fn=FunctionType(worker.run.__code__,{**worker.run.__globals__,'PREPARATION':Preparation(),'current_gate':lambda *a:'synthetic-current-boot',
   'graph_provider':lambda:graph,'run_arm':arm,'os':S(sched_getaffinity=lambda _:set(allocation),sched_setaffinity=lambda _,c:calls.append(('restore',list(c))))})
  assert fn(plan,{'synthetic':True},RAMPath('/RAM/actor-pair'))==int(fail)
  assert calls[-1]==('restore',allocation)
  return seen
 positive=case(False);negative=case(True)
 assert positive==['native','candidate'] and negative==['native']
 return dict(actual_run_bytecode=True,positive_arm_order=positive,late_failure_restores_affinity=True,
  parent_and_actor_resources='RAM collaborators only; actual process fit held')
def main():
 assert os.sched_getaffinity(0)=={44} and os.environ['CUDA_VISIBLE_DEVICES']==''
 assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
 resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2);signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s')));signal.alarm(120)
 begin=time.monotonic();sys.pycache_prefix='/tmp/e2b-independent-actor-source-no-cache-'+str(os.getpid());sys.addaudithook(audit)
 pp=H/(A+'preparation-v1.json');pref=ref(pp);assert pref['sha256']=='8df8ac647cee769695cd395d5dd5fb31bac0792e975d91d5af6b8dc2a487b4dc'
 prep=json.loads(pp.read_bytes());published=copy.deepcopy(prep['source_sha256']);assert len(published)==126 and not prep['current_source_differences_from_historical']
 pins=[]
 for suffix in ('runtime-v1.py','worker-v1.py','prepare-v1.py','proof-v1.py','proof-v1.json','guide-v1.md'):
  path=H/(A+suffix)
  if suffix.endswith('.md'):ALLOWED_JSON.add(path)
  pin=ref(path);assert path.stat().st_mode&0o222==0 and published[str(path)]==pin['sha256'];pins.append(pin)
 author_report=json.loads((H/(A+'proof-v1.json')).read_bytes())
 assert author_report['passed'] and len(author_report['gates'])==13 and len(author_report['negative_controls'])==33
 worker=load(H/(A+'worker-v1.py'));author=load(H/(A+'proof-v1.py'))
 author.READ=0;author.LIMIT=32*2**20
 author.read=lambda path:Path(path).read_bytes()
 author.READS={str(H/(A+'runtime-v1.py')):next(p for p in pins if p['path'].endswith('runtime-v1.py'))}
 binding=load(H/'e2b-grpo-inference-fused-gemv-lora-resume-20261011-expand-binding-v1.py')
 ordering=author.constructor_chain(binding,(ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu_worker.py').read_text())
 boot=author.bootstrap_controls((H/(A+'runtime-v1.py')).read_bytes(),worker)
 owners=author.owner_controls(worker)
 graph=worker.graph_provider();code,prov=worker.fork_source(graph);assert len(prov['private_seams'])==6;compile(code,'private_six_source_seams','exec')
 restored=code
 for a,b in reversed(prov['private_seams']):assert restored.count(b)==1;restored=restored.replace(b,a,1)
 assert restored==graph.fork_source()[0]
 original=json.loads((H/'e2b-grpo-eight-request-resume-20261008-packet-v1.json').read_bytes())
 root=full_map_gate(worker,prep,pref,original,published);affinity=affinity_controls(worker)
 for suffix in ('worker-v1.py','runtime-v1.py'):
  old=sys.argv;sys.argv=['physical_defaultoff']
  try:
   with contextlib.redirect_stdout(io.StringIO()) as out:exec(compile((H/(A+suffix)).read_bytes(),str(H/(A+suffix)),'exec'),dict(__name__='__main__',__file__=str(H/(A+suffix))))
   assert json.loads(out.getvalue())['GPU_calls']==0
  finally:sys.argv=old
 assert not any(n in sys.modules for n in ('torch','vllm','triton','numpy','transformers'))
 report=dict(schema='e2b_private_expand_actor_independent_source_review_v1',source_review_passed=True,blockers=[],created_utc=datetime.now(timezone.utc).isoformat(),
  preparation=pref,packet=pins,reviewed_source_sha256=published,reused_author_controls=dict(proof=pins[4],gates=13,negative_controls=33),
  focused=dict(constructor_source_order=ordering,bootstrap=boot,external_owners=owners,source_whole_inverse=True,private_source_seams=6,
   full_published_map_root_gate=root,pair_affinity=affinity,physical_default_off=True),
  holds=['Fresh E2B checkpoint/header/adapter/current owner/interpreter/root/lease/resource authority','Actual classic constructor/compiler/profile/capture/registered library and represented actor inputs',
   'Actual original one-request graph/normalizer/q/RNG/commit/cleanup witnesses','Controlled whole actor gain','Actual K6/real rewards/learner/whole GRPO cycle/fit/quality'],
  scope='Source and kernel-free RAM collaborators; original retained512-token request per arm, not actual K6 or full actor numerical proof. Counters observe eager/warmup/capture Python calls, not every graph replay.',
  resource=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_bytes=2**30,wall_limit_seconds=120,source_metadata_cap_bytes=32*2**20,
   single_cap_bytes=2**21,read_bytes=READ_BYTES,wall_seconds=time.monotonic()-begin,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
  actual_actions=dict(GPU=0,framework_imports=0,processes=0,services=0,HTTP=0,queue=0,model_header_library_tensor_trace_archive_payload_bytes=0))
 with OUT.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
 print(json.dumps(dict(passed=True,map_count=len(published),report=str(OUT),resource=report['resource'])));signal.alarm(0)
if __name__=='__main__':main()
