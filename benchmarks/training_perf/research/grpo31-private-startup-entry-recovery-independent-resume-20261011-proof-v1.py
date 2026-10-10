"""Independent physical entry and frozen map delta; no model or service execution."""
import ast,builtins,contextlib,copy,hashlib,io,json,os,resource,signal,sys,time,types
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
P='grpo31-private-startup-entry-recovery-resume-20261011-';I='grpo31-private-startup-entry-recovery-independent-resume-20261011-'
OLD='grpo31-private-actor-megakernel-startup-resume-20261011-';PARENT='grpo31-private-startup-parent-resume-20261011-'
OUT=H/(I+'review-v1.json');MD=H/(I+'review-v1.md')
EXPECTED={'assembly-v1.py':(2036,'f3c3674706f0a3bc047bf1fc319652bb409560fe07b3e58630f8292e39bf52b6'),
 'worker-v1.py':(1280,'3a78e843caaecb4f2dcf642493a2325b5f0dc4086746b8cd84250cd03248c3d1'),
 'site-v1.py':(1224,'8ba711a1577cb68ed2e8ee014cc1166a0cc78e41fa9036cbf25458cb60f3f146'),
 'parent-v1.py':(1811,'a8453aea145afe2801f753ea9421eea682c046445416302dd35694258bfdd56a'),
 'preparation-v1.json':(57558,'9a0c1be7f2e63d0153f61b9cd777d18f252521c1af94ae21b4d7c8c081199e95'),
 'parent-preparation-v1.json':(55548,'c2d8f3c9958093aaef26038b7c574f8e6185fae656bd88e1420cce9e7dac29db'),
 'proof-v1.py':(15963,'fcf89c6e1e368bab343e3d44b723c56a0bdfbac62f26ddd577a9a31f342d33c6'),
 'proof-v1.json':(3668,'d5f830af16c8f327a520c07f49d3221611bb2bfede9f95e708dcdb95cfaf7b88'),
 'guide-v1.md':(3577,'028ee57fa6452f6a2c9aaa7627262b46f831376453bd1dc8fed62392646e9f95')}
def require(value,message):
 if not value:raise ValueError(message)
def main():
 started=time.monotonic();require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'CPU44/math1/empty CUDA')
 resource.setrlimit(resource.RLIMIT_AS,(1<<30,)*2);resource.setrlimit(resource.RLIMIT_CPU,(115,115));signal.alarm(120);sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/'+I+'source-only'
 extra={H/(OLD+'preparation-v1.json'),H/(PARENT+'preparation-v1.json'),H/'grpo31-private-startup-parent-independent-resume-20261011-review-v1.json'}
 allowed={H/(P+n) for n in EXPECTED}|extra;reads={}
 def audit(event,args):
  if event=='import':require(str(args[0]).split('.')[0] not in ('torch','vllm','triton','numpy','transformers','safetensors','pynvml'),'No framework import')
  if event in ('subprocess.Popen','os.system','socket.connect'):raise ValueError('No service/process/network action')
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=Path(os.fsdecode(args[0])).absolute();mode,flags=args[1:3];writing=isinstance(mode,str) and any(c in mode for c in 'wax+') or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing:require(path in (OUT,MD),'Only owned review outputs');return
  if path.is_relative_to(ROOT):
   require(path in allowed or path.is_relative_to(H) and path.suffix=='.py' or path==ROOT/'grpo_workstation_lab/adapters/vllm30_v2_activation_v5.py','No runtime/model/header/library/archive reads')
   size=path.stat().st_size;require(size<=2<<20,'Single source/metadata2MiB');reads[str(path)]=reads.get(str(path),0)+size;require(sum(reads.values())<=32<<20,'Source/metadata32MiB')
  else:require(not str(path).startswith(('/proc/','/dev/')),'No live runtime/device reads')
 sys.addaudithook(audit)
 def pin(path):
  raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
 def module(path):
  m=types.ModuleType('independent_'+path.stem);m.__file__=str(path);exec(compile(path.read_bytes(),str(path),'exec'),vars(m));return m
 packet={n:pin(H/(P+n)) for n in EXPECTED}
 for name,(size,digest) in EXPECTED.items():require((packet[name]['bytes'],packet[name]['sha256'])==(size,digest) and (H/(P+name)).stat().st_mode&0o222==0,'Exact frozen packet '+name)
 prep=json.loads((H/(P+'preparation-v1.json')).read_bytes());parentprep=json.loads((H/(P+'parent-preparation-v1.json')).read_bytes())
 oldprep=json.loads((H/(PARENT+'preparation-v1.json')).read_bytes());oldreview_path=H/'grpo31-private-startup-parent-independent-resume-20261011-review-v1.json'
 oldreview=json.loads(oldreview_path.read_bytes());oldreviewpin=pin(oldreview_path)
 require(oldreview['source_review_passed'] is True,'Reused original292 parent review')
 oldmap=oldprep['source_sha256'];newmap=parentprep['source_sha256'];require(len(oldmap)==292 and len(newmap)==299 and len(prep['source_sha256'])==298,'Exact292/298/299 counts')
 require(all(newmap.get(k)==v for k,v in oldmap.items()),'Every old source identity preserved; no drops/changes')
 delta={k:v for k,v in newmap.items() if k not in oldmap}
 expected_delta={str((H/(P+n)).relative_to(ROOT)):packet[n]['sha256'] for n in ('assembly-v1.py','worker-v1.py','site-v1.py','parent-v1.py','proof-v1.py','preparation-v1.json')}
 expected_delta[str((H/(PARENT+'preparation-v1.json')).relative_to(ROOT))]=pin(H/(PARENT+'preparation-v1.json'))['sha256']
 require(delta==expected_delta,'Only exact seven named delta sources')
 require(newmap=={**prep['source_sha256'],str((H/(P+'preparation-v1.json')).relative_to(ROOT)):packet['preparation-v1.json']['sha256']},'Private298 plus privatePREP is exact parent299')
 fixture=module(H/(P+'proof-v1.py'));prior=fixture.module(H/(OLD+'assembly-v1.py'));fixed=fixture.module(H/(P+'assembly-v1.py'));parent=fixture.module(H/(P+'parent-v1.py'))
 require(fixed._inverse==fixed._original and parent._inverse==parent._original,'Whole assembly/parent source inverse')
 require(ast.dump(prior.worker_tree(),include_attributes=False)==ast.dump(fixed.worker_tree(),include_attributes=False) and ast.dump(prior.activation_tree(),include_attributes=False)==ast.dump(fixed.activation_tree(),include_attributes=False),'Native actor worker and activation source transformations unchanged')
 for suffix in ('worker-v1.py','site-v1.py'):
  current=(H/(P+suffix)).read_text();inverse=current.replace(P+'assembly-v1.py',OLD+'assembly-v1.py').replace(packet['assembly-v1.py']['sha256'],'3d84f18e09a4f18caa42690e17a20e82e9383fe65782ebed9c2343a3ae85f513')
  require(inverse==(H/(OLD+suffix)).read_text(),'Only worker/site path+assembly SHA changed')
 authority=parent.authority();require(authority.ASSEMBLY==H/(P+'assembly-v1.py') and authority.ASSEMBLY_SHA==packet['assembly-v1.py']['sha256'] and parent.PREPARATION==H/(P+'parent-preparation-v1.json'),'Current parent authority/assembly/PREP identities')
 negatives=[]
 def reject(name,call,expected=ValueError):
  try:call()
  except expected as error:negatives.append(dict(name=name,error=str(error)));return
  raise ValueError('Invalid source descriptor accepted '+name)
 reject('exact_original_missing_file',lambda:fixture.physical(H/(OLD+'worker-v1.py'),old=True),NameError)
 try:fixture.physical(H/(P+'worker-v1.py'))
 except fixture.NativeExecReached:pass
 else:raise ValueError('Actual repaired physical worker did not reach native exec sentinel')
 reject('compiled_file_identity_mismatch',lambda:fixture.physical(H/(P+'worker-v1.py'),mismatch=True))
 for name,change in (
  ('old_worker_command',lambda m:m['command'].__setitem__(3,str(H/(OLD+'worker-v1.py')))),
  ('policy',lambda m:m.__setitem__('policy_version','other')),
  ('role',lambda m:m.__setitem__('diagnostic_role','compactor')),
  ('site_path',lambda m:m['private_actor_startup'].__setitem__('generated_site_path','/wrong/site.py')),
  ('site_source',lambda m:m['private_actor_startup'].__setitem__('site_source',{'sha256':'0'*64})),
  ('assembly_source_SHA',lambda m:m['source_sha256'].__setitem__(str((H/(P+'assembly-v1.py')).relative_to(ROOT)),'0'*64))):
  reject(name,lambda change=change:fixture.physical(H/(P+'worker-v1.py'),manifest_change=change))
 for suffix in ('assembly-v1.py','worker-v1.py','parent-v1.py'):
  path=H/(P+suffix);argv=sys.argv[:];sys.argv=[str(path)];capture=io.StringIO()
  try:
   with contextlib.redirect_stdout(capture):exec(compile(path.read_bytes(),str(path),'exec'),dict(__name__='__main__',__file__=str(path)))
  finally:sys.argv=argv
  value=json.loads(capture.getvalue());require(value.get('actor_launches',value.get('GPU_service_queue_actions'))==0,'Physical defaultoff zero actions')
 require(not any(k in sys.modules for k in ('torch','vllm','triton','numpy','transformers','safetensors')),'No framework loaded')
 gates=dict(exact_nine_frozen_packet_pins=True,all_old292_sources_unchanged_only_seven_named_delta=True,exact_private298_parent299_maps_published=True,whole_assembly_parent_and_worker_site_inverses=True,original_actor_native_activation_math_request_unchanged=True,current_parent_authority_private_assembly_and_PREP_identity=True,actual_physical_worker_main_load_run_worker_TMP_environment_before_exec=True,original_NameError_and_seven_entry_identity_negatives=True,three_sanitized_physical_defaultoff_entries=True)
 reviewed={**newmap,**{str(Path(v['path']).relative_to(ROOT)):v['sha256'] for v in packet.values()}}
 report=dict(schema='grpo31_private_startup_entry_recovery_independent_source_review_v1',source_review_passed=True,passed=True,blockers=[],gates=gates,packet_pins=packet,reviewed_source_sha256=reviewed,parent_PREP_source_sha256=newmap,exact_new_source_delta=delta,reused_original_parent_review=oldreviewpin,negative_controls=negatives,scope='Full physical worker main/hash/load and actual repaired assembly/run_worker/original worker through private TMP, three original metadata exports and environment to native exec sentinel. Model/header/source authority is an explicit RAM collaborator; no actual actor execution.',queue_wrapper_scope='Original wrapper cannot extract run from thin parent. A separate root-owned wrapper successor must first load verified thin parent and extract run from its exact _compiled source while preserving authority override; compatibility is not earned by this packet review.',dispatch_allowed=False,actual_startup_or_calibration_eligible=False,actual_payload_bytes=0,actual_GPU_service_queue_lease_calls=0,framework_imports=0,qualification_promoted=False,resources=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_cap_bytes=1<<30,wall_cap_seconds=120,source_metadata_cap_bytes=32<<20,single_cap_bytes=2<<20,source_metadata_bytes=sum(reads.values()),wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 require(not OUT.exists() and not MD.exists(),'New owned review files only');OUT.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
 MD.write_text('Large startup entry-recovery independent source review PASS. All nine frozen packet pins match; every prior292 source entry remains exact. The private298/parent299 map delta contains only the seven declared new provider/preparation paths. Whole-source inverses preserve the actor worker, activation transforms, parent ownership/lease/cleanup and original native/q/context/request/math contracts.\n\nPhysical original worker reproduces the missing __file__ NameError. Physical repaired main/hash/load/run_worker executes the actual compiled original actor body through private TMP, three metadata exports and environment cleanup to a native-exec sentinel. One file-identity and six source/command/policy/site negatives reject; all three sanitized default-off entrypoints perform zero actions. Preflight model/header authority is explicitly a RAM collaborator. No model/header/library/archive/state/trace payload, framework, GPU, service or live lock was read or executed.\n\nThe original queue wrapper cannot consume the thin parent directly. A separately reviewed root wrapper successor must load the verified thin module, extract its exact compiled run and preserve its current authority override and inherited borrowed-lock lifecycle. Fresh root assembly/authority/permit/manifest/resource/owner/lease admission and actual startup/HTTP/M1/fullcycle/fit/quality remain held.\n')
 print(json.dumps(dict(passed=True,gates=len(gates),negatives=len(negatives),resources=report['resources'])))
if __name__=='__main__':main()
