"""Independent source-only exact placement postcheck reader review."""
import ast,builtins,contextlib,hashlib,io,json,os,resource,sys,tempfile,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import ModuleType,SimpleNamespace,MethodType,FunctionType
H=Path(__file__).resolve().parent;ROOT=H.parents[2];P='sft31-current-placement-postcheck-recovery-resume-20261011-'
OUTPUT=H/(P+'reader-independent-review-v1.json');GUIDE=OUTPUT.with_suffix('.md')
EXPECTED={'reader-v1.py':'fc0e8f51e152918b6bd54f9bbaeeb7b6743e1e2a937c2210b85e0807eae3a70d','reader-proof-v1.py':'72c2877eb114768925e9b972e6ef4f2567338937c77f5c0aaac0d2be3edfbd56','reader-proof-v1.json':'d80d14b9a3f09906df20c7b39245d2b45513690493aa0293bc9434c567b85b05','reader-preparation-v1.json':'d80d14b9a3f09906df20c7b39245d2b45513690493aa0293bc9434c567b85b05','reader-guide-v1.md':'554aeae376cbf3cd6df9cbe6568d6675d1158622e3af1fd8414002c5ef1f8103'}
def load(path,name):
 m=ModuleType(name);m.__file__=str(path);exec(compile(path.read_bytes(),str(path),'exec'),vars(m));return m
def pin(path):
 path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def definition(source,name):return next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
def rejects(call):
 try:call()
 except (ValueError,KeyError,AssertionError) as e:return dict(type=type(e).__name__,message=str(e))
 raise AssertionError('Unsafe source control accepted')
def main():
 started=time.monotonic();assert os.sched_getaffinity(0)=={43} and os.environ['CUDA_VISIBLE_DEVICES']==''
 assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
 resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);resource.setrlimit(resource.RLIMIT_CPU,(59,59));sys.dont_write_bytecode=True
 sys.pycache_prefix='/tmp/RP_independent_no_pyc_'+str(os.getpid());tempfile.tempdir='/tmp';reads={};temporary=[];original_temp=tempfile.TemporaryDirectory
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
  assert (path.is_relative_to(H) or path==H.parent/'gpu_queue.py') and path.suffix in ('.py','.json','.md') and path.stat().st_size<=2<<20
  assert not any(s in path.name for s in ('reader-result','reader-source-closure','reader-runtime-closure','reader-finite','reader-failure','actual-source-closure','actual-runtime-closure','actual-finite'))
  reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=32<<20
 sys.addaudithook(audit);assets={}
 for name,digest in EXPECTED.items():
  path=H/(P+name);r=pin(path);assert r['sha256']==digest and path.stat().st_mode&0o777==0o444;assets[r['path']]=r
 prepared=json.loads((H/(P+'reader-preparation-v1.json')).read_bytes());assert prepared['passed'] and all(prepared['gates'].values())
 w=load(H/(P+'reader-v1.py'),'independent_RP_reader');baseline={};actual_runtime_source=w.runtime_source;actual_outer_source=w.outer_source
 def runtime_transform(source,base):baseline['runtime']=source;return actual_runtime_source(source,base)
 def outer_transform(source,base):baseline['outer']=source;return actual_outer_source(source,base)
 w.runtime_source,w.outer_source=runtime_transform,outer_transform;reader,provider=w.load();base=reader._placement_base
 captured=[];original_compile=reader.compile
 def capture(source,filename,*args,**kwargs):captured.append((filename,source));return original_compile(source,filename,*args,**kwargs)
 reader.compile=capture;runtime,helpers,sourceclose,controller,worker=reader.bind();reader.compile=original_compile
 assert reader._composed_source==actual_outer_source(baseline['outer'],base) and reader._placement_runtime_source==actual_runtime_source(baseline['runtime'],base)
 finite=next(s for f,s in captured if f.endswith(':whole_Adam6_finite_inverse'));assert hashlib.sha256(finite.encode()).hexdigest()==prepared['unchanged_finite_source_sha256']
 assert reader._recovery_controller_source==reader._recovery_controller_original.replace("        lengths = [batches[0]['per_rank'][rank]['input_tokens']] + [batches[(step - 1) % 6]['per_rank'][rank]['input_tokens'] for step in range(1, n + 1)]",'        lengths = selected_lengths(report, rank, plan, policy)',1)
 assert reader._recovery_source_close_source.replace('_recovered_C0(receipt,None,meta,plan,manifest,review)','receipt["exit_code"] == 0',1)==reader._recovery_source_close_original
 # All other actual runtime predicates are preserved, including ordered rank state and selected trajectory.
 old=definition(baseline['runtime'],'close');new=definition(reader._placement_runtime_source,'close')
 old_calls=[ast.get_source_segment(baseline['runtime'],n) for n in ast.walk(old) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='require']
 new_calls=[ast.get_source_segment(reader._placement_runtime_source,n) for n in ast.walk(new) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='require']
 removed=[s for s in old_calls if s not in new_calls];assert len(removed)==3 and all(any(label in s for label in ('Actual bounded C0 before success readout','Actual cohort summary','Wholechild/controller/board/host caps')) for s in removed)
 assert "actual['initial_adapter_sha256']==prior_result['per_rank'][rank]['initial_adapter_sha256']" in reader._placement_runtime_source
 assert 'rows=trajectory(actual,plan,N,rank);' in reader._placement_runtime_source and '_placement_row(row,plan,rank)' in reader._placement_runtime_source
 validator=load(Path(w.VALIDATOR['path']),'exact_unchanged_failure_validator');record=json.loads(Path(w.RECOVERY['path']).read_bytes());independent=json.loads(Path(w.INDEPENDENT['path']).read_bytes())
 plan=json.loads(Path(base.GPU_AP['path']).read_bytes());manifest=json.loads(Path(base.GPU_MF['path']).read_bytes())
 contract={key:True for key in base.REQUIRED_KEYS|w.EXTRA_KEYS};contract.update(GPU_AP=base.GPU_AP,GPU_MF=base.GPU_MF,GPU_source_admission=base.GPU_SOURCE_ADMISSION,lease_provider=base.LEASE,state_descriptor_provider=base.STATE,root_admission_helper=base.ROOT_HELPER,postcheck_recovery=w.RECOVERY,postcheck_recovery_review=w.INDEPENDENT,queue_source_provider=w.QUEUE,recovery_resource_scope=w.RESOURCE_SCOPE,cost=reader.COST,job_label=reader.JOB_LABEL,reader=pin(H/(P+'reader-v1.py')))
 outer=dict(label=validator.LABEL,exit_code=1,reason='completed',timed_out=False,wall_seconds=65.637549830,command=[str(ROOT/'benchmarks/.venv/bin/python'),str(H/(w.OLD+'controller-v1.py')),'--run','--plan',str(validator.AP),'--output',str(validator.JOB/'worker')])
 child=dict(exit_code=0,mode='candidate',plan_SHA256=validator.AP_SHA,command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(H/(w.OLD+'worker-v1.py')),'--run','--plan',str(validator.AP),'--mode','candidate','--output',str(validator.ACTIVE)],whole_child_wall_seconds=64.)
 declared={w.RECOVERY['path']:record,w.INDEPENDENT['path']:independent,str(validator.JOB/'receipt.json'):outer,str(validator.ACTIVE/'receipt.json'):child};calls=[]
 def pinned(self,ref):
  calls.append(ref)
  if ref['path'] in declared:
   expected=w.RECOVERY if ref['path']==w.RECOVERY['path'] else w.INDEPENDENT if ref['path']==w.INDEPENDENT['path'] else record['evidence'][ref['path']]
   assert ref==expected;return deepcopy(declared[ref['path']])
  assert ref in (base.LEASE,base.STATE,base.ROOT_HELPER,w.QUEUE);return {}
 meta=runtime.Metadata();meta.pinned=MethodType(pinned,meta);negatives=[]
 for key in sorted(base.REQUIRED_KEYS|w.EXTRA_KEYS):
  before=len(calls);error=rejects(lambda:reader._root_review_contract({k:v for k,v in contract.items() if k!=key},meta));assert len(calls)==before;negatives.append(dict(name='missing_'+key,error=error,reads_before_rejection=0))
 reader._root_review_contract(contract,meta)
 for key in ('postcheck_recovery','postcheck_recovery_review','queue_source_provider'):
  altered=deepcopy(contract);altered[key]['sha256']='0'*64;error=rejects(lambda:reader._root_review_contract(altered,meta));negatives.append(dict(name='wrong_'+key,error=error))
 for key in ('exact_failed_outer_postcheck_recovery_authorized','sampled_resource_recovery_authorized','recovery_resource_scope'):
  altered=deepcopy(contract);altered[key]=False;error=rejects(lambda:reader._root_review_contract(altered,meta));negatives.append(dict(name='unauthorized_'+key,error=error))
 real_log=w.log_metadata
 def declared_log(meta,ref,*_):assert ref==record['evidence'][str(validator.JOB/'log.txt')];return 'Strict RAM log fixture\nValueError: Exact varying-length packing volume and every fill restoration\n'
 w.log_metadata=declared_log
 try:
  assert w.recovered_C0(outer,child,meta,plan,manifest,contract,validator,reader)
  for key,value in [('exit_code',0),('timed_out',True),('resource_violation',{'test':1}),('reason','failed'),('label','generic_other_job')]:
   declared[str(validator.JOB/'receipt.json')]={**outer,key:value};error=rejects(lambda:w.recovered_C0(outer,child,meta,plan,manifest,contract,validator,reader));negatives.append(dict(name='outer_'+key,error=error))
  declared[str(validator.JOB/'receipt.json')]=outer
  declared[str(validator.ACTIVE/'receipt.json')]={**child,'exit_code':1};error=rejects(lambda:w.recovered_C0(outer,child,meta,plan,manifest,contract,validator,reader));negatives.append(dict(name='failed_child',error=error));declared[str(validator.ACTIVE/'receipt.json')]=child
  class MissingPath(type(Path())):
   def exists(self):assert str(self)==str(validator.JOB/'worker/result.json');return False
  fixture_validator=SimpleNamespace(**vars(validator));fixture_validator.JOB=MissingPath(str(validator.JOB))
  summary=w.parent_summary(meta,contract,plan,manifest,outer,child,{'measured_loop':{'updates':6}},fixture_validator,reader)
  assert w.summary_gate(summary,6) and w.resources(summary,child,outer,plan,meta,contract)
  assert all(summary[k] is None for k in ('peak_tree_RSS_bytes','peak_board_increment_MiB','sensor_coverage')) and summary['fit_qualified'] is False
  for key,value in [('peak_tree_RSS_bytes',plan['budget']['RAM_bytes'] if 'RAM_bytes' in plan['budget'] else 180<<30),('peak_board_increment_MiB',plan['budget']['GPU_memory_MiB']),('sensor_coverage','full'),('fit_qualified',True)]:
   error=rejects(lambda:w.resources({**summary,key:value},child,outer,plan,meta,contract));negatives.append(dict(name='invented_'+key,error=error))
  for key,value in [('productive_Adam_updates',5),('original_outer_exit_code',0),('original_parent_summary_missing',False)]:
   error=rejects(lambda:w.summary_gate({**summary,key:value},6));negatives.append(dict(name='summary_'+key,error=error))
  for name,bad_child,bad_outer in [('child_deadline',{**child,'whole_child_wall_seconds':plan['budget']['child_seconds']+1},outer),('outer_deadline',child,{**outer,'wall_seconds':plan['budget']['controller_seconds']+1})]:
   error=rejects(lambda:w.resources(summary,bad_child,bad_outer,plan,meta,contract));negatives.append(dict(name=name,error=error))
  for source,message in ((reader._composed_source,'Actual successful C0 before current/archive phase'),(reader._recovery_source_close_source,'Successful actual C0 required before postrun source closure'),(reader._placement_runtime_source,'Actual bounded C0 before success readout')):
   node=next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and any(isinstance(a,ast.Constant) and a.value==message for a in n.value.args))
   code=compile(ast.Module(body=[node],type_ignores=[]),'<independent_exact_three_C0_gates>','exec');scope=dict(require=w.require,receipt=outer,child=child,meta=meta,plan=plan,manifest=manifest,review=contract,_recovered_C0=lambda receipt,child,meta,plan,manifest,review:w.recovered_C0(receipt,child,meta,plan,manifest,review,validator,reader))
   exec(code,scope);error=rejects(lambda:exec(code,{**scope,'receipt':{**outer,'exit_code':0}}));negatives.append(dict(name=message,error=error))
  # Finally restoration on exact closure success, mismatch, and original verifier failure.
  worker.read=lambda _:None;worker.write=lambda *_:None;before=(worker.read,worker.write)
  def emit(active,plan):worker.write(active/'all-rank-combined-closure.json',record['corrected_closure_in_memory'])
  assert w.verify_recovered({'verify_combined':emit},worker,meta,plan,validator,None)==record['corrected_closure_in_memory'] and (worker.read,worker.write)==before
  def mismatch(active,plan):worker.write(active/'all-rank-combined-closure.json',dict(passed=True))
  def failed(*_):raise ValueError('retained_original_validation_failure')
  for name,fn in [('closure_mismatch',mismatch),('primary_validation_failure',failed)]:
   error=rejects(lambda:w.verify_recovered({'verify_combined':fn},worker,meta,plan,validator,None));assert (worker.read,worker.write)==before;negatives.append(dict(name=name,error=error,callbacks_restored=True))
 finally:w.log_metadata=real_log
 with tempfile.TemporaryDirectory(prefix='independent_recovery_log_') as directory:
  path=Path(directory)/'synthetic_log.txt';path.write_text('source-only fixture\n');r=pin(path);m=runtime.Metadata();assert w.log_metadata(m,r,reader.COST,reader._provider_bytes)=='source-only fixture\n'
  assert w.log_metadata(m,r,reader.COST,reader._provider_bytes)=='source-only fixture\n' and m.bytes==r['bytes']
  error=rejects(lambda:w.log_metadata(runtime.Metadata(),{**r,'sha256':'0'*64},reader.COST,reader._provider_bytes));negatives.append(dict(name='wrong_log_SHA',error=error))
  error=rejects(lambda:w.log_metadata(runtime.Metadata(),r,{**reader.COST,'metadata_source_bytes':reader._provider_bytes+r['bytes']-1},reader._provider_bytes));negatives.append(dict(name='log_pre_read_budget',error=error))
 assert pin(w.QUEUE['path'])==w.QUEUE;queue_source=Path(w.QUEUE['path']).read_text()
 assert 'sum(group_processes(process.pid).values()) > job["max_ram_gib"] * 2**30' in queue_source
 assert 'snapshot["gpus"][int(i)]["memory_mib"] - active["baseline_memory"][int(i)] > cap' in queue_source
 assert 'error = f"{type(exception).__name__}: {exception}"' in queue_source and 'if violation is not None:' in queue_source
 physical_raw=(H/(w.OLD+'reader-proof-v1.py')).read_text();physical=ast.get_source_segment(physical_raw,definition(physical_raw,'physical_entry'))
 physical=base.change(physical,[("def checked(review,meta):wrapper.root_review_contract(review,meta);seen.append('complete12keys')","def checked(review,meta):reader._root_review_contract(review,meta);seen.append('complete18keys')"),("['review','pin','pin','pin','complete12keys','pin','before_close']","['review','pin','pin','pin','pin','pin','pin','complete18keys','pin','before_close']")])
 scope=dict(globals());exec(compile(physical,'<independent_recovery_physical_entry>','exec'),scope);entry=scope['physical_entry'](w,reader,provider,contract)
 assert reader.COST==prepared['future_cost'] and reader.training_counts(6)==prepared['expected_counts']
 assert not any(n in sys.modules for n in ('torch','triton','numpy','safetensors','transformers','pynvml'))
 reviewed={**{p:r['sha256'] for p,r in assets.items()},**{p:pin(p)['sha256'] for p in reads if p.endswith('.py')},w.VALIDATOR['path']:w.VALIDATOR['sha256']}
 gates=dict(exact_frozen_sibling_reader_packet=True,three_specific_C0_inverses_only=True,all_unrelated_actual_runtime_predicates_preserved=True,current_selected_policy_controller_one_length_seam=True,complete18_root_keys_and_exact_recovery_review_queue_pins=True,full_original_failure_validator_exact_pins_reused=True,missing_parent_is_separate_memory_descriptor=True,measured_peaks_coverage_and_fit_explicitly_unknown=True,sampled_queue_enforcement_source_pinned_not_observed_coverage=True,log_stable_hash_and_pre_read_budget=True,closure_equal_to_pinned_proof_and_finally_callbacks=True,physical_entry_before_all_actual_phases=True,finite_body_counts_and_cost_unchanged=True,no_actual_artifacts_framework_GPU_reads=True)
 result=dict(schema='independent_exact_placement_postcheck_recovery_reader_source_review_v1',source_review_passed=True,passed=True,blockers=[],gates=gates,reviewed_source_sha256=reviewed,packet_pins=assets,postcheck_recovery=w.RECOVERY,postcheck_recovery_review=w.INDEPENDENT,queue_source_provider=w.QUEUE,negative_controls=negatives,physical_entry=entry,removed_original_runtime_predicates=removed,resource_scope=w.RESOURCE_SCOPE,peak_resource_observations=None,sensor_coverage=None,fit_qualified=False,recovered_timing_qualified=False,original_outer_exit_code=1,child_exit_code=0,original_failed_C0_and_missing_parent_immutable=True,reused_preparation=assets[str(H/(P+'reader-proof-v1.json'))],unchanged_finite_source_sha256=hashlib.sha256(finite.encode()).hexdigest(),reused_all42_and_export_controls=dict(selected_lengths=prepared['selected_lengths'],export_controls=prepared['export_controls']),future_cost=reader.COST,
  scope='Independent sibling reader source review. Exact source composition, three failed-C0 predicates and changed descriptor/resource/log/closure interfaces execute with strict declared RAM metadata. Existing complete all42 policy/controller semantic proof and byte-identical finite/export tests are reused. The parent flags formerly supplied by a missing summary are derived through mandatory source/current per-rank runtime predicates; the replaced resource predicate admits only configured sampled enforcement/no reported violation and explicitly unknown peaks, coverage and fit. No actual job/stat/archive/runtime/state/tensor/trace reads or source admission/qualification are earned.',actual_job_archive_runtime_state_tensor_trace_bytes=0,actual_finite_passes=0,framework_imports=0,GPU_calls=0,actual_readout_held=True,all_qualification_held=True,resources=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_cap_bytes=512<<20,wall_cap_seconds=60,source_metadata_bytes=sum(reads.values()),source_metadata_cap=32<<20,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),utc=datetime.now(timezone.utc).isoformat())
 assert not OUTPUT.exists() and not GUIDE.exists();OUTPUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');GUIDE.write_text('Exact placement postcheck recovery reader independent source review PASS.\n\nThe original outer exit1 and child exit0 remain explicit and immutable. All three changed C0 gates require the pinned known packing-volume failure, exact child/AP/MF/log and independent validator receipt. The controller changes only selected rank lengths; unrelated runtime predicates, selected objective/trajectory, rank initialization, native arithmetic/counts/cleanup and one Adam6 finite body remain inherited. Existing all42 semantic and export controls are reused.\n\nThe missing parent stays missing. A distinct RAM descriptor uses actual child wall and conservative whole-job controller upper bound; measured peaks, sensor coverage and fit remain unknown. Queue source establishes configured sampled process-group/board enforcement only; exceptions and terminal polling prevent any full-coverage inference. Explicit root authorization of this narrower scope is mandatory. Focused negatives reject fabricated peaks/cap substitutions, generic failures, missing authorizations/provider keys, incorrect logs/closure and deadlines; metadata callbacks restore even on failure.\n\nPhysical entry stops before actual closure. Actual source/archive/all-rank runtime/descriptors/leases and one separately permitted finite pass remain held, as do timing/energy comparability and every numerical or quality promotion. This source review read no actual job/archive/runtime/state/tensor/trace data and used no framework or GPU.\n')
 for path in (Path(__file__),OUTPUT,GUIDE):path.chmod(0o444)
 print(json.dumps(dict(passed=True,gates=len(gates),negatives=len(negatives),pins=[pin(p) for p in (Path(__file__),OUTPUT,GUIDE)],resources=result['resources'])))
if __name__=='__main__':main()
