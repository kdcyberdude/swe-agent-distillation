"""Independent exact root helper RAM construction; original actor review reused."""
import ast,contextlib,copy,hashlib,io,json,os,resource,signal,sys,time,types
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
P='e2b-grpo-private-expand-root-assembly-resume-20261011-';I='e2b-grpo-private-expand-root-assembly-independent-resume-20261011-'
OUT=H/(I+'review-v1.json');MD=H/(I+'review-v1.md')
EXPECTED={'assemble-v1.py':(17409,'1ffdd61d9ddb188682ce235b3f508d4e50dec7fcf1a5425ac31e7486514a1685'),
 'proof-v1.py':(17195,'3240a8c38313e40266806e8992ee639562aecfc61fdbea00905eac2fefa30be0'),
 'proof-v1.json':(3309,'16fe30499c057eb44e126cf0e93f66127f96f169748c57e664ec0c48ef22e79e'),
 'preparation-v1.json':(12600,'a8c4396e6f2a673ec41626e357520fb41c0f186d2007a55ebfab4612ce1f469e'),
 'guide-v1.md':(2995,'f34b529d85d279f79357b963f2edf102140c24a894ec52bc655241d6d2fdb6bb')}
def require(value,message):
 if not value:raise ValueError(message)
def main():
 started=time.monotonic();require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'CPU44/math1/empty CUDA')
 resource.setrlimit(resource.RLIMIT_AS,(1<<30,)*2);signal.alarm(120);sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/'+I+'source-only'
 reads={};extra={H/'e2b-grpo-private-expand-actor-resume-20261011-preparation-v1.json',H/'e2b-grpo-private-expand-actor-independent-resume-20261011-review-v1.json',H/'e2b-grpo-root-currentboot-identity-resume-20261011-result-v1.json',H/'e2b-grpo-root-currentboot-interpreter-resume-20261011-result-v1.json',H/'e2b-grpo-eight-request-resume-20261008-packet-v1.json'}
 allowed=extra|{H/(P+n) for n in EXPECTED}
 def audit(event,args):
  if event=='import':require(str(args[0]).split('.')[0] not in ('torch','triton','numpy','transformers','safetensors','vllm','pynvml'),'No framework import')
  if event in ('subprocess.Popen','os.system','socket.connect'):raise ValueError('No process/service/network action')
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=Path(os.fsdecode(args[0])).absolute();mode,flags=args[1:3];writing=isinstance(mode,str) and any(c in mode for c in 'wax+') or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing:require(path in (OUT,MD),'Only owned review output writes');return
  if path.is_relative_to(ROOT):
   require(path in allowed or path==ROOT/'benchmarks/training_perf/gpu_queue.py' or path.is_relative_to(H) and path.suffix=='.py','No actual model/header/DSO/archive/runtime reads')
   size=path.stat().st_size;require(size<=2<<20,'Single source/metadata2MiB');reads[str(path)]=reads.get(str(path),0)+size;require(sum(reads.values())<=32<<20,'Source/metadata32MiB')
  else:require(not str(path).startswith(('/proc/','/dev/')),'No actual proc/device reads')
 sys.addaudithook(audit)
 def pin(path):
  raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
 packet={n:pin(H/(P+n)) for n in EXPECTED}
 for name,(size,digest) in EXPECTED.items():require((packet[name]['bytes'],packet[name]['sha256'])==(size,digest) and (H/(P+name)).stat().st_mode&0o222==0,'Exact frozen packet '+name)
 # Expose only run's locals at its final return; its complete helper/actor/queue fixture remains exact.
 path=H/(P+'proof-v1.py');tree=ast.parse(path.read_bytes());tree.body=tree.body[:-1]
 run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run');require(isinstance(run.body[-1],ast.Return) and ast.unparse(run.body[-1].value)=='result','Exact author fixture return seam')
 run.body[-1]=ast.parse('return result, locals()').body[0]
 fixture={ '__name__':'independent_assembly_fixture','__file__':str(path)}
 exec(compile(ast.fix_missing_locations(tree),str(path)+':fixture_return_only','exec'),fixture)
 result,local=fixture['run']();require(result['source_review_passed'] is True and result['actual_admission_outputs']==0,'Full actual helper/actor/queue RAM fixture passes')
 ns,prep=local['ns'],local['prep'];published={**prep['source_sha256'],**{v['path']:v['sha256'] for v in packet.values()}}
 require(len(prep['source_sha256'])==126 and local['review']['reviewed_source_sha256']==prep['source_sha256'],'Exact previously reviewed126 map')
 products=local['products'];require(products['plan']['source_sha256']=={**prep['source_sha256'],ns['PREP']['path']:ns['PREP']['sha256']} and len(products['plan']['source_sha256'])==127,'Exact PREP+self actor map; no assembly superset')
 restored=copy.deepcopy(products['packet']);original=local['original'];restored['graphics_session']=original['graphics_session'];restored['checkpoint_identity']['stat']=original['checkpoint_identity']['stat'];restored['actor']['checkpoint_identity']['stat']=original['actor']['checkpoint_identity']['stat'];require(restored==original,'Whole objective/request packet inverse')
 require(products['authority']['actual_actor_runtime_earned'] is False and all(products['authority'][k] is False for k in ('performance_qualified','quality_qualified','whole_cycle_qualified')),'No assembly runtime or quality earning')
 main_ns,ram,writes=local['main_ns'],local['ram'],local['writes'];Parser=local['Parser'];decision=local['decision'];cost_ref=local['cost_ref'];dispatch_ref=local['dispatch_ref'];review_ref=local['assembly_review_ref'];decision_ref=local['decision_ref'];newneg=[]
 def execute_review(value):
  writes.clear();fresh=ns['ref'](review_ref['path'],value);d={**decision,'independent_assembly_review':fresh};dref=ns['ref'](decision_ref['path'],d)
  ram[review_ref['path']]=ns['encoded'](value);ram[decision_ref['path']]=ns['encoded'](d)
  Parser.parse_args=lambda self:types.SimpleNamespace(assemble=True,decision=dref['path'],decision_sha=dref['sha256'],cost=cost_ref['path'],cost_sha=cost_ref['sha256'],dispatch=dispatch_ref['path'],dispatch_sha=dispatch_ref['sha256'])
  types.FunctionType(ns['main'].__code__,main_ns)()
 # The positive helper consumes the SAME full map published by this independent artifact.
 review_value=dict(source_review_passed=True,blockers=[],reviewed_source_sha256=published)
 execute_review(review_value);require(len(writes)==5,'Published complete map produces exactly five RAM create-only outputs')
 for key in (str(H/'e2b_actor_density_v1.py'),str(ROOT/'benchmarks/training_perf/gpu_queue.py'),str(H/'e2b-grpo-private-expand-actor-resume-20261011-runtime-v1.py'),str(H/'e2b-grpo-private-expand-actor-resume-20261011-worker-v1.py'),str(H/(P+'assemble-v1.py'))):
  bad=copy.deepcopy(review_value);bad['reviewed_source_sha256'].pop(key)
  try:execute_review(bad)
  except (ValueError,KeyError) as error:require(writes=={},'Missing published provider rejects before products');newneg.append(dict(name='published_provider_missing_'+Path(key).name,error=str(error)))
  else:raise ValueError('Published map omission accepted '+key)
 for name,mutate in (
  ('review_source_pass',lambda d:d.update(source_review_passed=False)),('review_blocker',lambda d:d.update(blockers=['held']))):
  bad=copy.deepcopy(review_value);mutate(bad)
  try:execute_review(bad)
  except ValueError as error:require(writes=={},'Review hold rejects before products');newneg.append(dict(name=name,error=str(error)))
  else:raise ValueError('Review hold accepted')
 execute_review(review_value);writes.clear();good_parse=Parser.parse_args
 for field in ('decision','decision_sha','cost','cost_sha','dispatch','dispatch_sha'):
  values=vars(good_parse(None)).copy();values[field]=None;Parser.parse_args=lambda self,values=values:types.SimpleNamespace(**values)
  try:types.FunctionType(ns['main'].__code__,main_ns)()
  except ValueError as error:require(writes=={},'Missing root input rejects before products');newneg.append(dict(name='missing_root_input_'+field,error=str(error)))
  else:raise ValueError('Missing root input accepted '+field)
 Parser.parse_args=good_parse
 bad=copy.deepcopy(local['context']);bad['source_sha256']={**bad['source_sha256'],'/extra/helper.py':'a'*64}
 try:ns['construct'](prep,local['review'],local['identity'],original,local['dispatch'],local['interpreter'],bad,local['refs'])
 except ValueError as error:newneg.append(dict(name='current_source_context_superset',error=str(error)))
 else:raise ValueError('Current source map superset accepted')
 require(not any(k in sys.modules for k in ('torch','triton','numpy','transformers','safetensors','vllm')),'No framework loaded')
 report=dict(schema='e2b_private_expand_root_assembly_independent_source_review_v1',passed=True,source_review_passed=True,blockers=[],reviewed_source_sha256=published,packet_pins=packet,reused_actor_review=ns['REVIEW'],current_identity_receipt=ns['IDENTITY'],current_interpreter_receipt=ns['INTERPRETER_IDENTITY'],gates=dict(exact_five_frozen_packet_pins=True,earlier126_actor_source_review_reused=True,actual_helper_main_RAM_create_only_allfive_outputs=True,published_map_same_as_positive_fixture_full126_plus_helper=True,actual_actor_current_gate_and_original_queue_validate=True,exact127_plan_separate_manifest_provenance_no_superset=True,whole_packet_inverse_and_no_runtime_qualification=True,fresh_dispatch_owner_compute_resource_source_and_defaultoff_guards=True),reused_focused_author_fixture=result,additional_negative_controls=newneg,scope='Exact helper main and frozen actor current_gate/original queue.validate bytecode under declared source-digest tokens, SHA-checked retained compact metadata and RAM output records. Actual current software/tokenizer/model/header/DSO bytes are not hashed or read in this review; root source rehash and fresh dispatch remain required.',actual_admission_outputs=0,actual_payload_header_DSO_archive_trace_bytes=0,actual_framework_GPU_service_queue_lease_actions=0,dispatch_allowed=False,qualification_promoted=False,future_cost=ns['FUTURE_COST'],resources=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_cap_bytes=1<<30,wall_cap_seconds=120,source_metadata_cap_bytes=32<<20,single_cap_bytes=2<<20,source_metadata_bytes=sum(reads.values()),wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 require(not OUT.exists() and not MD.exists(),'New owned review only');OUT.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
 MD.write_text('Small private actor root assembly independent source review PASS. The five frozen packet pins match. The exact helper main consumes the same complete published126-provider-plus-helper map used by this review and creates only its five declared outputs in RAM with xb. The original actor current_gate and queue.validate accept the generated127-source plan/manifest; extra actor source keys and objective changes reject. The packet inverse changes only graphics and both reviewed mount-stat bindings.\n\nFocused fresh dispatch/currentboot/UUID/owner/compute/interpreter/port/lease/disk/service and all-six-free guards, missing published providers, blocked review, current-map superset, existing outputs and physical default-off controls pass. The earlier actor126 integration checks are reused. Source hashing is an explicit exact-token collaborator; compact root identity/interpreter receipts are SHA-checked metadata, with no payload rehash. No canonical assembly output, model/header/DSO/archive/trace/framework/GPU/service/queue/lease action occurred.\n\nRoot must independently rehash its current software/metadata under the declared64MiB aggregate/32MiB single cap, provide fresh dispatch/decision/cost/owner/resource evidence and seal the create-only outputs. Actual classic constructor/capture/registered operation on actor inputs, original request witness, fit, controlled actor gain, complete GRPO cycle and quality remain held.\n')
 print(json.dumps(dict(passed=True,gates=8,author_negatives=len(result['negative_controls']),new_negatives=len(newneg),resources=report['resources'])))
if __name__=='__main__':main()
