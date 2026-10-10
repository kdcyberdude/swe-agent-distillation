"""One bounded small-metadata pass; actual failure kept, no job writes/payloads."""
import ast,hashlib,importlib.util,json,math,os,resource,sys,time,types
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREFIX='sft31-current-placement-postcheck-recovery-resume-20261011-'
OUTPUT=HERE/(PREFIX+'proof-v1.json')
def main():
 started=time.monotonic();assert os.sched_getaffinity(0)=={43} and os.environ['CUDA_VISIBLE_DEVICES']==''
 assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
 resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);resource.setrlimit(resource.RLIMIT_CPU,(59,59));sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/postcheck_recovery_unused_'+str(os.getpid())
 files={};pins={};total=0;job_reads=[]
 path=HERE/(PREFIX+'validator-v1.py');spec=importlib.util.spec_from_file_location('metadata_only_exact_recovery_validator',path);v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
 allowed={v.JOB/'receipt.json',v.JOB/'log.txt',v.ACTIVE/'receipt.json',v.ACTIVE/'result.json'}
 allowed|={v.ACTIVE/f'{stem}-rank{rank}.json' for rank in range(6) for stem in ('raw-resident-route','centered-attention-update1-backward','GPU-accum-update1-grouped-binding')}
 def audit(event,args):
  if event=='import':assert str(args[0]).split('.')[0] not in ('torch','triton','numpy','transformers','safetensors','pynvml')
  if event!='open' or not isinstance(args[0],(str,bytes)):return
  p=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
  writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing:assert p==OUTPUT;return
  if not p.is_relative_to(ROOT):return
  assert p in allowed or p.is_relative_to(HERE),'Only named small actual job records or research source/metadata'
  assert p.suffix in ('.py','.json','.md','.txt') and 'training-state' not in p.name and '.trace.' not in p.name
 sys.addaudithook(audit)
 def read(path):
  nonlocal total
  p=Path(path).resolve();key=str(p)
  if key in files:return files[key]
  require(not p.is_symlink() and p==p.resolve() and p.is_file(),'Canonical regular named metadata');size=p.stat().st_size
  require(size<=2<<20 and total+size<=8<<20,'Small single2MiB/aggregate8MiB metadata/source budget')
  raw=p.read_bytes();require(len(raw)==size,'Stable small record length');total+=size
  pins[key]=dict(path=key,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
  data=raw.decode() if p.suffix in ('.py','.md','.txt') else json.loads(raw);files[key]=data
  if p in allowed:job_reads.append(key)
  return data
 require=v.require
 read(path);read(HERE/(PREFIX+'proof-v1.py'))
 plan=read(v.AP);manifest=read(v.MF);policy=read(v.POLICY);receipt=read(v.JOB/'receipt.json');child=read(v.ACTIVE/'receipt.json');log=read(v.JOB/'log.txt')
 v.failure_gate(receipt,child,log,plan,manifest,pins)
 result=read(v.ACTIVE/'result.json');require(result['assignment']=='hardware_aware_fixed_policy' and result['placement_policy_sha256']==v.POLICY_SHA and result['numerical_cohort']=='large_SFT_fixed_hardware_aware_rank_placement_v1','Exact actual placement result/cohort')
 require(result['placement_orders_by_batch']==[b['order_by_rank'] for b in policy['batches']] and result['uuids']==plan['GPU_UUIDs'],'Exact all-six placement orders/UUIDs')
 require(result['measured_loop']['updates']==6 and len(result['per_rank'])==6,'Child all-six genuine completed Adam6')
 source=read(v.CONTROLLER);worker_source=read(v.WORKER)
 require(pins[str(v.WORKER)]['sha256']==plan['source_sha256'][str(v.WORKER)],'Exact inherited count source')
 count_scope={'require':require};exec(compile(v.definition(worker_source,'counts'),'<unchanged_exact_count_provider>','exec'),count_scope)
 captured=[];worker=types.SimpleNamespace(CAP=plan['two_buffer_prefetch']['raw_cap_bytes_per_rank'],counts=count_scope['counts'],read=read,write=lambda path,value:captured.append(dict(path=str(path),value=value)))
 original=v.checker(source,worker,policy,False);corrected=v.checker(source,worker,policy,True)
 try:original['verify_combined'](v.ACTIVE,plan)
 except ValueError as error:require(str(error)=='Exact varying-length packing volume and every fill restoration','Reproduce only exact retained failing predicate')
 else:raise AssertionError('Original stale assignment unexpectedly accepted')
 require(not captured,'Failed original verifier writes nothing')
 corrected['verify_combined'](v.ACTIVE,plan);require(len(captured)==1 and captured[0]['value']['passed'],'Every other original verifier conjunct passes unchanged')
 table=[]
 for rank,report in enumerate(result['per_rank']):
  lengths=v.selected_lengths(report,rank,plan,policy);scope=read(v.ACTIVE/f'centered-attention-update1-backward-rank{rank}.json')['manual_attention_scopes'][0]
  oldlengths=[plan['original_corpus']['batches'][0]['per_rank'][rank]['input_tokens']]+[b['per_rank'][rank]['input_tokens'] for b in plan['original_corpus']['batches']]
  table.append(dict(rank=rank,selected_warm_and_Adam_lengths=lengths,old_expected_volume=sum(original['packed_volume'](x) for x in oldlengths),selected_expected_volume=sum(corrected['packed_volume'](x) for x in lengths),actual_packing=scope['packing_ledger'],actual_fused=scope['fused_ledger'],incoming_fill=scope['incoming_fill'],final_fill=scope['final_fill'],fill_counts={k:scope['fill_ledger'][k] for k in ('entries','completed','restored')}))
  group=read(v.ACTIVE/f'GPU-accum-update1-grouped-binding-rank{rank}.json')['stats']
  require(group['reuse']['methods_restored'] and group['reuse']['source_guard_failures']==0 and group['reuse']['input_guard_misses']==0,'Original grouped native source and restoration retained')
 for i,b in enumerate(plan['original_corpus']['batches']):
  require(sum(result['per_rank'][r]['rows'][i+1]['input_tokens'] for r in range(6))==b['global_input_tokens'] and sum(result['per_rank'][r]['rows'][i+1]['target_tokens'] for r in range(6))==b['global_target_tokens'],'Whole-example global input/supervised totals unchanged')
 negatives=[]
 def reject(label,fn):
  try:fn()
  except (ValueError,KeyError,AssertionError):negatives.append(label);return
  raise AssertionError('Accepted '+label)
 for field,value in (('exit_code',2),('timed_out',True),('reason','other_failure')):
  bad=deepcopy(receipt);bad[field]=value;reject('outer_'+field,lambda bad=bad:v.failure_gate(bad,child,log,plan,manifest,pins))
 bad=deepcopy(child);bad['exit_code']=1;reject('failed_child',lambda:v.failure_gate(receipt,bad,log,plan,manifest,pins))
 reject('other_postcheck_error',lambda:v.failure_gate(receipt,child,log+'other failure',plan,manifest,pins))
 for field,value in (('placement_witness',{}),('input_tokens',1),('target_tokens',1),('global_target_tokens',1),('profiled',True),('batch_index',5)):
  bad=deepcopy(result['per_rank'][0]);bad['rows'][0][field]=value;reject('row_'+field,lambda bad=bad:v.selected_lengths(bad,0,plan,policy))
 bad=deepcopy(result['per_rank'][0]);bad['rows'].pop();reject('missing_row',lambda:v.selected_lengths(bad,0,plan,policy))
 mutations=[('packing_ledger','forward_packed_elements',1),('packing_ledger','backward_packed_elements',1),('fused_ledger','elements',1),('fill_ledger','restored',1),('scope','final_fill',not table[0]['incoming_fill']),('scope','native_class_unchanged',False)]
 key=str(v.ACTIVE/'centered-attention-update1-backward-rank0.json');saved=files[key]
 for family,field,value in mutations:
  altered=deepcopy(saved);target=altered['manual_attention_scopes'][0];target=target if family=='scope' else target[family];target[field]=value;files[key]=altered
  reject(family+'_'+field,lambda:corrected['verify_combined'](v.ACTIVE,plan));files[key]=saved
 require(len(captured)==1,'Negative controls cannot publish a closure')
 require(not any(n in sys.modules for n in ('torch','triton','numpy','transformers','safetensors','pynvml')),'No framework imported')
 evidence=dict(schema='exact_placement_failed_outer_postcheck_CPU_recovery_v1',passed=True,packing_postcheck_recovery_passed=True,source_only_math_unchanged=True,child_metadata_original6_counts_and_cleanup_passed=True,outer_C0_failed_immutable=True,child_exit_code=0,outer_exit_code=1,job_label=v.LABEL,
  all42_selected_example_and_global_objective_witnesses_passed=True,whole_verifier_inverse_only_rank_length_lookup=True,all_other_original_verifier_predicates_retained=True,
  original_failure_reproduced='Exact varying-length packing volume and every fill restoration',per_rank=table,counts=count_scope['counts'](6),negative_controls=negatives,
  evidence=pins,corrected_closure_in_memory=captured[0]['value'],job_artifact_writes=0,actual_framework_GPU_calls=0,tensor_payload_bytes=0,actual_archive_reads=0,
  recovered_timing_qualified=False,source_archive_full_closure_passed=None,terminal_finite_passed=None,qualification={k:False for k in ('numerical','pilot','broader_quality','controlled_gain','sustained_MFU','hardware_limit','time_to_equivalent_quality')},
  remaining_holds=['Independent recovery review','New placement recovery reader with exact failed-C0 exception gate','Full admitted source/archive and all-rank runtime/descriptor/lease closure','One terminal/local Adam6 finite payload pass under separate root cost','Fresh matching-control/numerical/quality and comparable accounting'],
  resources=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=512<<20,wall_hard_seconds=60,source_metadata_bytes=total,source_metadata_cap=8<<20,small_actual_metadata_paths_read_once=job_reads,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),created_utc=datetime.now(timezone.utc).isoformat())
 assert not OUTPUT.exists();OUTPUT.write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n');OUTPUT.chmod(0o444)
 print(json.dumps(dict(passed=True,negative_controls=len(negatives),proof_path=str(OUTPUT),proof_bytes=OUTPUT.stat().st_size,proof_sha256=hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),resources=evidence['resources'])))
if __name__=='__main__':main()
