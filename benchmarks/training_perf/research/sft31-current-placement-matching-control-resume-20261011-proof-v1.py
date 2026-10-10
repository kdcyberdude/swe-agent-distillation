"""Source/identity-only matching control proof; no unchanged math fixtures."""
import ast,builtins,hashlib,importlib.util,json,os,resource,sys,tempfile,time,types
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREFIX='sft31-current-placement-matching-control-resume-20261011-'
OUTPUT=HERE/(PREFIX+'proof-v1.json');PREPARATION=HERE/(PREFIX+'prepare-integration-v1.json')
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def ref(path):
 p=Path(path).resolve();raw=p.read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def main():
 started=time.monotonic();assert os.sched_getaffinity(0)=={43} and os.environ['CUDA_VISIBLE_DEVICES']==''
 assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
 resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);resource.setrlimit(resource.RLIMIT_CPU,(59,59));sys.dont_write_bytecode=True
 sys.pycache_prefix='/tmp/matching_control_never_created_'+str(os.getpid());tempfile.tempdir='/tmp'
 temporary=[];original_temp=tempfile.TemporaryDirectory
 class DeclaredTemporary(original_temp):
  def __enter__(self):name=super().__enter__();temporary.append(Path(name).resolve());return name
 tempfile.TemporaryDirectory=DeclaredTemporary;reads={};declared=set()
 def audit(event,args):
  if event=='import':assert str(args[0]).split('.')[0] not in ('torch','triton','numpy','transformers','safetensors','pynvml')
  if event!='open' or not isinstance(args[0],(str,bytes)):return
  path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
  writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing:assert path in (OUTPUT,PREPARATION) or any(path.is_relative_to(t) for t in temporary);return
  if any(path.is_relative_to(t) for t in temporary) or not path.is_relative_to(ROOT) or not path.exists():return
  assert '/results/' not in str(path) and '/source_archive/' not in str(path) and '.trace.json' not in path.name
  assert path.suffix in ('.py','.json','.md') and (path.is_relative_to(HERE) or str(path) in declared)
  if path.is_file():assert path.stat().st_size<=2<<20;reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=32<<20
 sys.addaudithook(audit)
 prep=load(HERE/(PREFIX+'prepare-v1.py'),'fresh_original_matching_prepare');worker=prep.worker;plan=prep.build();declared.update(plan['source_sha256'])
 prior=worker.read(prep.PRIOR);metadata={'schema','prepared_utc','job_label','source_check','source_preparation_verification','source_sha256','root_binding','held_commands','future_queue_schema','hold_reason'}
 assert set(plan)==set(prior) and all(plan[k]==v for k,v in prior.items() if k not in metadata)
 assert plan['default_off'] and not plan['dispatch_allowed'] and plan['declared_earned_field_changes']==prior['declared_earned_field_changes']
 assert worker.inverse==worker.original
 route=worker.build_route(plan,None);tensor=route.namespace['training_source'](Path(plan['selected_worker_snapshot']).read_text(),'candidate')
 tensor_sha=hashlib.sha256(tensor.encode()).hexdigest();assert tensor_sha==prior['source_check']['executed_training_source_sha256']=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
 ast.parse(tensor);compile(tensor,'<exact_ReadyV4_matching_tensor>','exec')
 assert route.namespace['__file__']==str(worker.ENTRY) and route.namespace['queued_leases'].__globals__ is route.namespace
 assert not any(k in route.namespace for k in ('_placement_route','_gate_up_cache_marker','_gate_up_cache_terminal'))
 contract=plan['root_binding']['matching_control'];placement=worker.read(contract['placement_preparation']['path'])
 assert contract['assignment']=='original' and contract['unprofiled'] and not contract['cache_enabled'] and not contract['backward_prefetch_enabled']
 assert plan['GPU_UUIDs']==placement['GPU_UUIDs'] and plan['budget']==placement['budget'] and plan['original_corpus']==placement['original_corpus']
 assert plan['sustained_runtime']==placement['sustained_runtime'] and contract['productive_updates']==6 and contract['productive_batch_indices']==list(range(6))
 assert contract['metric_boundary']==plan['sustained_runtime']['metric_boundary'] and contract['same_interval_board_energy_required'] and not contract['instrumented_V6_comparison_allowed']
 assert worker.counts(6)==worker._control_ready.counts(6)
 path=HERE/'sft31-current-gate-up-base-cache-resume-20261010-integration-proof-v3.py';raw=path.read_text()
 assert hashlib.sha256(raw.encode()).hexdigest()=='29f7188b544ef8e6506edf19dc8cdfcb96226010119d7647ec9c5d4cba648653'
 node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='launch');original_launch=ast.get_source_segment(raw,node)
 changes=(('        gate_up_cache_prerequisites=worker._cache_refs,reviewed_source_sha256=', '        reviewed_source_sha256='),
  ("'two_buffer_prefetch','gate_up_base_cache'", "'two_buffer_prefetch'"),
  ('retained_V2_first_argv_guard_rejection','wrong_ancestor_entry_first_argv_guard_rejection'))
 launch_source=original_launch
 for before,after in changes:assert launch_source.count(before)==1;launch_source=launch_source.replace(before,after,1)
 inverse=launch_source
 for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
 assert inverse==original_launch
 anchor='nested.append(frame.f_code.co_filename)';assert launch_source.count(anchor)==1
 launch_source=launch_source.replace(anchor,anchor+"\n                assert frame.f_globals['__file__']==str(worker.ENTRY)\n                assert '_placement_route' not in frame.f_globals and '_gate_up_cache_marker' not in frame.f_globals",1)
 # The metadata-only CB admission collaborator must not replace the real factory loader.
 anchor="            if event=='call' and frame.f_code.co_name=='main'";assert launch_source.count(anchor)==1
 launch_source=launch_source.replace(anchor,"            if event=='call' and frame.f_globals is physical and frame.f_code.co_name=='build_route':\n                frame.f_globals['load']=load\n"+anchor,1)
 scope=dict(globals());scope.update(NS=types.SimpleNamespace);exec(compile(launch_source,'<reused_actual_physical_matching_lease_fixture>','exec'),scope)
 physical=scope['launch'](worker,plan)
 assert physical['physical_main'] and physical['full_actual_admissions']>=2 and physical['complete_declared_argv_AP_MF_UUID_source_locks_and_descendant']
 # Real original argv guard must reject an ancestor worker path with current child argv.
 before="'--nproc-per-node=6','--',str(worker.ENTRY),";after="'--nproc-per-node=6','--',str(worker._control_ready.ENTRY),"
 assert launch_source.count(before)==1
 negative_scope=dict(globals());negative_scope.update(NS=types.SimpleNamespace)
 exec(compile(launch_source.replace(before,after,1),'<wrong_ancestor_entry_actual_lease_guard>','exec'),negative_scope)
 wrong_entry=negative_scope['launch'](worker,plan,old_control=True)
 assert wrong_entry['wrong_ancestor_entry_first_argv_guard_rejection'] and not wrong_entry['pre_model_stop']
 argv=sys.argv
 try:sys.argv=[str(HERE/(PREFIX+'controller-v1.py'))];controller=load(HERE/(PREFIX+'controller-v1.py'),'held_matching_controller')
 finally:sys.argv=argv
 assert controller.inverse==controller.original and controller.worker.ENTRY==worker.ENTRY
 observed=sorted(p for p in reads if p.endswith('.py'));missing=[p for p in observed if p not in plan['source_sha256']];assert not missing,missing
 # Only source imports are hashed here; untouched historical registry entries are reused.
 observed_pins={p:ref(p)['sha256'] for p in observed};assert all(plan['source_sha256'][p]==v for p,v in observed_pins.items())
 readyproof=ref(HERE/(worker.OLD+'proof-v4.json'));readyreview=ref(HERE/(worker.OLD+'independent-review-v4.json'))
 assert worker.read(readyproof['path'])['passed'] and worker.read(readyreview['path'])['source_review_passed']
 assert not any(n in sys.modules for n in ('torch','triton','numpy','transformers','safetensors','pynvml'))
 gates=dict(exact_worker_and_controller_identity_inverses=True,original_tensor_byte_exact_parse_compile=True,
 _all_protected_Ready_workload_flags_and_earned_fields_exact=True,original_rank_state_reset_Adam_checkpoint_and_objective_preserved=True,
  actual_factory_current_file_and_queued_globals=True,real_source_loader_restored_after_metadata_admission_collaborator=True,no_placement_cache_backward_or_profiler_callbacks=True,
  physical_main_full_admission_and_real_nested_leases=True,wrong_ancestor_entry_rejected_by_actual_argv_guard=True,
  complete_observed_imported_registry_and_source_pins=True,same_candidate_GPU_corpus_resource_and_interval_contract=True,
  exact_original_dynamic_counts=True,Ready_context_cleanup_evidence_reused=True,all_actual_qualification_and_dispatch_held=True)
 result=dict(schema='fresh_unprofiled_ReadyV4_original_assignment_matching_control_source_proof_v1',passed=True,gates=gates,
  source_only=True,default_off=True,dispatch_allowed=False,framework_imports=0,GPU_calls=0,actual_tensor_token_payload_reads=0,
  actual_job_archive_trace_reads=0,actual_queue_lock_calls=0,actual_admission_executed=False,unchanged_math_fixtures_rerun=0,
  executed_training_source_sha256=tensor_sha,physical_main=physical,wrong_ancestor_entry_control=wrong_entry,
  reviewed_source_sha256=dict(plan['source_sha256']),observed_imported_source_pins=observed_pins,unregistered_observed_sources=missing,
  matching_control=contract,reused_Ready_context_proof=readyproof,reused_Ready_independent_review=readyreview,
  remaining_holds=['Independent source review','Root helper/AP/MF/source admission and free exclusive GPUs0–5','Matching-control actual reader','Actual original-six fit/source/runtime/finite and numerical/accounting closure','Comparable timing/energy and broader quality; no600s or25% claim'],
  scope='Exact physical current identity/admission/real nested lease metadata controls stop before framework/model. Original Ready normal ready/full-context/cleanup evidence reused; no math fixture rerun. Final PREP adds only this source-proof receipt pin to tested registry.',
  resources=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=512<<20,wall_hard_seconds=60,source_metadata_bytes=sum(reads.values()),source_metadata_cap=32<<20,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),created_utc=datetime.now(timezone.utc).isoformat())
 assert not OUTPUT.exists();OUTPUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 final=prep.build(proof=ref(OUTPUT));assert not PREPARATION.exists();PREPARATION.write_text(json.dumps(final,indent=2,allow_nan=False)+'\n')
 print(json.dumps(dict(passed=True,gates=len(gates),proof=ref(OUTPUT),preparation=ref(PREPARATION),resources=result['resources'])))
if __name__=='__main__':main()
