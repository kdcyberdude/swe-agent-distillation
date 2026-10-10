"""Independent CPU-only private startup source and bounded RAM metadata review."""
import argparse,ast,builtins,contextlib,copy,encodings.unicode_escape,hashlib,io,json,os,re,resource,stat,struct,sys,tempfile,time
from pathlib import Path
from types import ModuleType,SimpleNamespace
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');HERE=ROOT/'benchmarks/training_perf/research'
P='grpo31-private-actor-startup-independent-resume-20261011-'
PACKET='grpo31-private-actor-megakernel-startup-resume-20261011-'
PREP=HERE/(PACKET+'preparation-v1.json')
PREP_SHA='d4611d6c08ade5f6b68200facdf48575db5362e27328c15a35e4373fb6499993'
def require(value,message):
 if not value:raise ValueError(message)
def digest(raw):return hashlib.sha256(raw).hexdigest()
def module(path):
 raw=path.read_bytes();m=ModuleType('_independent_private_startup_'+path.stem);m.__file__=str(path)
 exec(compile(raw,str(path),'exec'),vars(m));return m
def main():
 began=time.monotonic();require(os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'CPU43/source-only allocation')
 argparse.ArgumentParser();physical_bytes=0;reviewed={};gates=[];negatives=[];cleanup_phase=False
 with tempfile.TemporaryDirectory(prefix=P) as td:
  tmp=Path(td);allowed_outputs={HERE/(P+'review-v1.json'),HERE/(P+'review-v1.md')}
  def audit(event,args):
   nonlocal physical_bytes
   if event=='import' and str(args[0]).split('.')[0] in ('torch','vllm','triton'):raise ValueError('Framework import forbidden')
   if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
   if cleanup_phase and str(args[0]) in ('export','startup') and not args[2]&(os.O_WRONLY|os.O_RDWR):return
   path=Path(args[0]).resolve();writing=any(c in str(args[1]) for c in 'wax+') or bool(args[2]&(os.O_WRONLY|os.O_RDWR))
   if writing:require(path.is_relative_to(tmp) or path in allowed_outputs,'Reserved write rejected');return
   require(path.is_relative_to(tmp) or path.is_relative_to(ROOT) and path.suffix in ('.py','.json','.md','.jinja'),'Source/compact metadata only')
   size=path.stat().st_size;require(size<=2<<20,'Single-file cap');physical_bytes+=size;require(physical_bytes<=16<<20,'Aggregate read cap')
  sys.addaudithook(audit)
  prep_raw=PREP.read_bytes();require(len(prep_raw)==52966 and digest(prep_raw)==PREP_SHA,'Exact frozen preparation')
  prep=json.loads(prep_raw);reviewed[str(PREP)]=PREP_SHA
  for name,expected in prep['source_sha256'].items():
   path=ROOT/name;raw=path.read_bytes();require(digest(raw)==expected,'Current pinned source changed: '+name);reviewed[str(path)]=expected
  for spec in prep['packet'].values():
   raw=Path(spec['path']).read_bytes();require(len(raw)==spec['bytes'] and digest(raw)==spec['sha256'],'Frozen packet pin');reviewed[spec['path']]=spec['sha256']
  require(len(prep['source_sha256'])==268 and prep['source_count']==268,'Exact source registry')
  gates.append('All268 preparation source pins and seven frozen packet pins match')
  a=module(HERE/(PACKET+'assembly-v1.py'));d=a.diagnostic(prep['retained_original_packet']);r=a.route()
  for suffix in ('assembly-v1.py','worker-v1.py','site-v1.py'):
   path=HERE/(PACKET+suffix);namespace=dict(__name__='__main__',__file__=str(path));oldargv=sys.argv;sys.argv=[str(path)]
   try:
    with contextlib.redirect_stdout(io.StringIO()) as out:exec(compile(path.read_bytes(),str(path),'exec'),namespace)
    if suffix!='site-v1.py':require(json.loads(out.getvalue())['actor_launches']==0,'Default entry launched actor')
   finally:sys.argv=oldargv
  gates.append('Three actual physical default entries remain actor/framework-free')
  def reject(name,fn,exceptions=(ValueError,RuntimeError,KeyError,FileExistsError)):
   try:fn()
   except exceptions:negatives.append(name);return
   raise ValueError('Negative accepted: '+name)
  # The inverse checks in these actual pure source transformers execute.
  activation=a.activation_tree();worker=a.worker_tree();runner=r.private_runner_tree();site,site_original,changes=a.site_tree(d)
  for tree in (activation,worker,runner,site):compile(tree,'independent_actual_source_transform','exec')
  require(changes==dict.fromkeys(changes,1),'Original diagnostic site transform changed')
  calls=[ast.unparse(n) for n in ast.walk(site) if isinstance(n,ast.Call)]
  require(all(name in calls for name in ("install_resident(updated_policy=policy_version != 'base')",'install_head()','install_finish()','diagnostic.install_numeric(manifest_path)')),'Original residence/head/finish/numeric chain lost')
  require(a.provenance(a.TARGET)['compiled_AST_sha256']==digest(ast.dump(runner,include_attributes=False).encode()) and a.provenance('other') is None,'Compiled provenance exact/separate')
  argv=d.recipe('actor','RESUMHEADPP1INDEPENDENT1',8123)
  for flag,value in [('--pipeline-parallel-size','1'),('--tensor-parallel-size','1'),('--max-model-len','32768'),('--max-num-seqs','1'),('--max-num-batched-tokens','1024'),('--kv-cache-memory-bytes','4831838208'),('--max-lora-rank','32'),('--lora-dtype','bfloat16'),('--logprobs-mode','raw_logprobs')]:require(argv[argv.index(flag)+1]==value,'Original actor argv changed: '+flag)
  require('--lora-modules' not in argv and '--no-async-scheduling' in argv and '--enable-prefix-caching' in argv,'Original BASE sampler/adapter/scheduler recipe changed')
  gates.append('Actual whole activation/worker/runner inverses retain original TP1PP1 native argv and head/resident/numeric chain')
  # Loader origin/hash guards execute around an explicitly metadata-only body.
  class Loader:
   def __init__(self,name,path):self.path=str(path)
   def exec_module(self,m):exec(self.get_code(m.__name__),vars(m))
  receipts=[];events=[]
  loader_ns=dict(importlib=SimpleNamespace(machinery=SimpleNamespace(SourceFileLoader=Loader)),Path=Path,hashlib=hashlib,STAGED=r.RUNNER.parents[4],PINNED={a.TARGET:('vllm/v1/worker/gpu/model_runner.py','installed',r.RUNNER_SHA)},_private_target=a.TARGET,_private_runner_tree=lambda:ast.parse("metadata = _resident_decode_startup_witness('source_namespace')"),_private_export=lambda marker:events.append(marker) or {'descriptor':True},_private_provenance=a.provenance,validate_pins=lambda *args:None,digest=lambda path:digest(path.read_bytes()),_receipt=lambda directory,name,row:receipts.append(row),os=os,BOOT_ID='mock-boot',VERSION='0.30.0',time=time)
  loader_node=next(n for n in activation.body if isinstance(n,ast.ClassDef) and n.name=='_PinnedLoader')
  exec(compile(ast.Module(body=[loader_node],type_ignores=[]),'actual_private_loader','exec'),loader_ns)
  loader=loader_ns['_PinnedLoader'](a.TARGET,r.RUNNER,ROOT,tmp);loaded=ModuleType(a.TARGET);loaded.__file__=str(r.RUNNER);loader._exec_pinned(loaded)
  require(events==['source_namespace'] and loaded.metadata=={'descriptor':True} and receipts[0]['staged_sha256']==r.RUNNER_SHA and receipts[0]['private_compiled_source_transform']==a.provenance(a.TARGET),'Before-body binding/original pin/separate transform')
  wrong=ModuleType(a.TARGET);wrong.__file__=str(tmp/'wrong.py');reject('Loader wrong module origin',lambda:loader._exec_pinned(wrong))
  bad=loader_ns['_PinnedLoader'](a.TARGET,HERE/(PACKET+'site-v1.py'),ROOT,tmp);reject('Loader wrong staged source SHA',lambda:bad.get_code(a.TARGET))
  gates.append('Actual loader retains hash/origin checks and binds hook before the declared metadata body')
  # Full actual manifest_gate -> original diagnostic.preflight. Files that
  # would be runtime artifacts/proc data are strict bounded RAM descriptors.
  plan=copy.deepcopy(prep['startup_admission_template']);ident='RESUMHEADPP1INDEPENDENT1';manifest_path=a.LAB/'experiments'/ident/'manifest.json';unit='grpo-lab-'+ident.lower()+'.service'
  plan.update(root_authorized_once=True,root_lifecycle_admitted=True,actor_manifest_path=str(manifest_path),port=8123,private_preparation=dict(path=str(PREP),bytes=len(prep_raw),sha256=PREP_SHA),original_diagnostic_packet=prep['retained_original_packet'])
  inventory=json.loads((ROOT/'grpo_workstation_lab/inventory/hardware.json').read_bytes())['gpus']
  current_packet=json.loads(Path(prep['retained_original_packet']['path']).read_bytes())
  manifest=dict(diagnostic_schema=d.SCHEMA,diagnostic_role='actor',optimizer_admission=False,root_authorized_once=True,GPU_input_layout='none',policy_version='base',id=ident,unit=unit,current_diagnostic_packet=dict(path=plan['original_diagnostic_packet']['path'],sha256=plan['original_diagnostic_packet']['sha256']),source_sha256=dict(prep['source_sha256']),model_witness={'strict_RAM_model_observation':True},actor_manifest_kind=d.ACTOR_KIND,actor_argv=argv,command=a.worker_command(manifest_path),resource_request=dict(physical_gpu_indices=[0],gpu_uuids=[inventory[0]['uuid']],host_ram_peak_gib_estimate=64,cpu_threads=8,docker_slots=0,per_gpu_reserve_gib=2,timeout_seconds=4500,ports=[8123]))
  manifest['source_sha256'][str(PREP.relative_to(ROOT))]=PREP_SHA
  manifest['model_witness']['retained_receipt_path']=current_packet['retained_full_hash_receipt']['path']
  admission=tmp/'admission.json'
  def admission_spec():
   data=(json.dumps(plan,sort_keys=True)+'\n').encode();admission.write_bytes(data);return dict(path=str(admission),bytes=len(data),sha256=digest(data))
  manifest['private_actor_startup']=dict(schema='grpo31_private_actor_startup_manifest_extension_v1',admission=admission_spec(),preparation=plan['private_preparation'],site_source=prep['packet']['site-v1.py'],generated_site_path=str(manifest_path.parent/'private-startup-site/sitecustomize.py'),startup_export_directory=str(manifest_path.parent/'startup'))
  original_Path=Path
  class MemoryPath(type(Path())):
   def stat(self,*args,**kwargs):
    if self==manifest_path:return SimpleNamespace(st_size=len(self.read_bytes()),st_mode=stat.S_IFREG|0o600)
    return super().stat(*args,**kwargs)
   def read_bytes(self):
    if self==manifest_path:return json.dumps(manifest).encode()
    return super().read_bytes()
   def read_text(self,*args,**kwargs):
    if self==manifest_path:return self.read_bytes().decode()
    if self==Path('/proc/self/cgroup'):return '0::/strict-mock/'+unit
    return super().read_text(*args,**kwargs)
  old_a_path=a.Path;old_diagnostic=a.diagnostic;old_d_path=d.Path;old_d_os=d.os;old_model=d.model_witness
  a.Path=MemoryPath;a.diagnostic=lambda packet:d;d.Path=MemoryPath;d.os=SimpleNamespace(environ={'INVOCATION_ID':'a'*32});d.model_witness=lambda *args:manifest['model_witness']
  try:
   require(a.manifest_gate(manifest_path,runtime=True)[0]==manifest,'Full original source/manifest/argv/runtime gate')
   for key,value in [('root_authorized_once',False),('diagnostic_only',False),('root_lifecycle_admitted',False),('policy_version','updated'),('selected_layer',4)]:
    saved=plan[key];plan[key]=value;manifest['private_actor_startup']['admission']=admission_spec();reject('Admission '+key,lambda:a.manifest_gate(manifest_path,True));plan[key]=saved
   manifest['private_actor_startup']['admission']=admission_spec()
   for key,value in [('command',['wrong']),('actor_argv',['wrong']),('GPU_input_layout','failed-layout'),('optimizer_admission',True)]:
    saved=manifest[key];manifest[key]=value;reject('Manifest '+key,lambda:a.manifest_gate(manifest_path,True));manifest[key]=saved
   key=next(iter(current_packet['source_sha256']));saved=manifest['source_sha256'][key];manifest['source_sha256'][key]='0'*64
   reject('Original mandatory source digest',lambda:a.manifest_gate(manifest_path,True));manifest['source_sha256'][key]=saved
   saved=plan['root_runtime_limits'];plan['root_runtime_limits']={**saved,'outer_wall_seconds':301};manifest['private_actor_startup']['admission']=admission_spec();reject('External 300s envelope changed',lambda:a.manifest_gate(manifest_path,True));plan['root_runtime_limits']=saved;manifest['private_actor_startup']['admission']=admission_spec()
  finally:a.Path=old_a_path;a.diagnostic=old_diagnostic;d.Path=old_d_path;d.os=old_d_os;d.model_witness=old_model
  gates.append('Actual complete manifest/admission/original preflight source and argv guards pass with explicit RAM model/proc observations')
  # The real original checkpoint guard rejects device change before open.
  model_globals=d.model_witness.__globals__;saved={key:model_globals[key] for key in ('read','stat_identity','Path')};header_opens=[]
  class NoHeaderPath(MemoryPath):
   def open(self,*args,**kwargs):header_opens.append(str(self));raise AssertionError('No checkpoint/header access permitted')
  identity=dict(device=66308,inode=1,size=2,mtime_ns=3);model=ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
  model_globals.update(read=lambda path:dict(status='pass',original_full_hash_matches=True,sha256=d.BASE_SHA,model_path=str(model),current_file_identity=identity,boot_id='historical'),stat_identity=lambda path:{**identity,'device':66307},Path=NoHeaderPath)
  try:reject('Stale checkpoint device rejected before header',lambda:d.model_witness(model,'retained_RAM_receipt'));require(header_opens==[],'Stale stat reached checkpoint open')
  finally:model_globals.update(saved)
  gates.append('Original stale device stat rejection remains before checkpoint/header access; runtime rebind still held')
  # Actual export with bounded metadata-only result; partials retained.
  export_root=tmp/'export';export_root.mkdir();(export_root/'startup').mkdir(mode=0o700);export_manifest=export_root/'manifest.json';export_manifest.write_text('{}')
  old_route=a.route;old_gate=a.manifest_gate;old_env=os.environ.get(a.ENV)
  fake=dict(pid=123,boot_id='sourceboot',serving_M1_calibration_eligible=False)
  def fake_route(value):
   mr=ModuleType('_metadata_only_startup_route');vars(mr).update(vars(r));mr.startup_witness=lambda runner:value;return mr
  a.route=lambda:fake_route(dict(fake));a.manifest_gate=lambda *args,**kwargs:(dict(private_actor_startup={'admission':{'strict_RAM':True}},actor_argv=argv),None);os.environ[a.ENV]=str(export_manifest)
  try:
   result=a.export_startup('metadata-descriptor');path=Path(result['exported_path']);data=path.read_bytes();require(len(data)==result['exported_bytes']<=65536 and digest(data)==result['exported_sha256'] and stat.S_IMODE(path.stat().st_mode)==0o600,'64KiB immutable private export')
   reject('Duplicate create-only startup export',lambda:a.export_startup(None))
   a.route=lambda:fake_route(None);require(a.export_startup(None) is None,'Disabled startup produced output')
   a.route=lambda:fake_route(dict(fake,pid=124,extra='x'*65536));reject('Oversize startup metadata before write',lambda:a.export_startup(None));require(len(list((export_root/'startup').iterdir()))==1,'Oversize created file')
   a.route=lambda:fake_route(dict(fake,pid=125));(export_root/'startup').chmod(0o755);reject('Wrong startup directory permissions',lambda:a.export_startup(None))
  finally:a.route=old_route;a.manifest_gate=old_gate;(os.environ.pop(a.ENV,None) if old_env is None else os.environ.__setitem__(a.ENV,old_env))
  gates.append('Actual export enforces bounded exclusive nofollow private output and retains original duplicate/oversize failure behavior')
  # No runtime/cleanup policy replaced: frozen original source functions are
  # inherited unchanged. Reuse retained source proof's actual ownership probes.
  author=json.loads(Path(prep['packet']['proof-v1.json']['path']).read_bytes());require(author['passed'] is True and author['negative_controls']==14,'Frozen targeted ownership/source proof')
  worker_text=ast.unparse(worker);require('os.execvpe' in worker_text and 'd.preflight(path, runtime=True)' in worker_text and "'startup'" in worker_text,'Original worker entry lost')
  require(prep['actual_startup_eligible'] is False and prep['dispatch_ready'] is False and prep['actual_serving_M1_calibration_eligible'] is False and not any(prep['qualification'].get(k) for k in ('whole_GRPO_cycle','genuine_learner_eligible','training_quality','performance_qualified')),'Source packet promoted runtime or quality')
  gates.append('Original owned cleanup/resource policy inherited; source proof never admits startup/calibration or quality')
  require(not any(k.split('.')[0] in ('torch','vllm','triton') for k in sys.modules),'Framework imported')
  receipt=dict(schema='grpo31_private_actor_startup_independent_source_review_v1',passed=True,source_review_passed=True,blockers=[],gates=gates,negative_controls=negatives,reviewed_source_sha256=reviewed,source_registry_count=268,reused_ownership_proof=prep['packet']['proof-v1.json'],scope='Source/metadata only; actual complete preflight with RAM model/proc observations, real original stale-stat guard, loader metadata body mock and real bounded temporary export. No actor, library/model payload, framework or GPU.',root_runtime_holds=['Separately reviewed current diagnostic/model/header/fullhash receipt; original device66308 is stale against root-reported66307','Actual native-library fullhash/stat and process mapping/UUID owner join','Original parent lease/port/service/cgroup ownership and separately enforced300s resource lifecycle','Actual resident object/weight equivalence and serving M1 represented numerical calibration','Whole GRPO cycle/genuine learner/training quality/current phase share'],limitations=['Startup/library SHA is root-provided; hook verifies stat/mapping/format without reading library bytes','Root startup authority is a hashed JSON record; lifecycle/source-review refs and externally enforced300s limits must be independently bound by root before execution','Native staged file digest remains original; private compiled AST digest is separately disclosed','Cleanup guard probes reuse frozen author14 negatives; no redundant full ownership fixture rerun'],framework_imports=0,GPU_calls=0,actor_launches=0,actual_payload_bytes_read=0,runtime_eligible=False,calibration_eligible=False,performance_qualified=False,quality_qualified=False,resources=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',physical_source_and_metadata_read_bytes=physical_bytes,wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
  for suffix,obj in [('review-v1.json',receipt)]:
   path=HERE/(P+suffix);require(not path.exists(),'Append-only independent receipt');path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
  md=HERE/(P+'review-v1.md');require(not md.exists(),'Append-only review')
  md.write_text('Private large-GRPO startup source review PASS\n\nAll268 preparation pins and seven packet pins match. Actual activation/worker/runner source inverses retain the original BASE TP1PP1 argv and head/resident/numeric/scheduler chain. The loader keeps native staged hash and module-origin checks, binds the companion before the compiled body, and separately discloses the compiled AST digest. Actual complete admission/manifest/original preflight rejects altered source, argv, layout, optimizer authority and resource envelope using declared RAM model/proc observations. The real original checkpoint guard rejects device66308→66307 before any header open. The actual temporary startup exporter passes bounded exclusive nofollow output and rejects duplicate, oversize and wrong-directory controls.\n\nThis is source PASS only. Root current diagnostic/model/header/native-library authority, exact process/GPU UUID join, lease/port/service ownership and enforced300s lifecycle remain held. Original inherited4500s worker timeout has not become a300s enforcement receipt. Library SHA remains separately root-hashed; startup validates stat/mapping and records that digest, without independently hashing payload. No actual startup/resident objects, serving M1 calibration, phase share, full GRPO learner or quality/performance qualification is earned. Frozen author ownership probes are reused; no framework, model/library/tensor/trace/archive payload or GPU was accessed.\n')
  print(json.dumps(dict(passed=True,gates=len(gates),negatives=len(negatives),resources=receipt['resources'])))
  cleanup_phase=True
if __name__=='__main__':main()
