"""Independent small-metadata review; no payload, archive, GPU or job writes."""
import ast,hashlib,importlib.util,json,math,os,resource,signal,sys,time,types
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-current-placement-postcheck-recovery-resume-20261011-'
OUTPUT=HERE/(PREFIX+'validator-independent-review-v1.json')
MD=OUTPUT.with_suffix('.md')
def main():
 started=time.monotonic();assert os.sched_getaffinity(0)=={44} and os.environ['CUDA_VISIBLE_DEVICES']==''
 assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
 resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);signal.alarm(60);sys.dont_write_bytecode=True
 files={};pins={};total=0;gates=[];negatives=[];writes=[]
 validator=HERE/(PREFIX+'validator-v1.py');proof_path=HERE/(PREFIX+'proof-v1.json')
 spec=importlib.util.spec_from_file_location('independent_exact_recovery_validator',validator)
 v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
 allowed={validator,proof_path,HERE/(PREFIX+'proof-v1.py'),HERE/(PREFIX+'design-v1.md'),Path(__file__),v.AP,v.MF,v.POLICY,v.CONTROLLER,v.WORKER,v.JOB/'receipt.json',v.JOB/'log.txt',v.ACTIVE/'receipt.json',v.ACTIVE/'result.json'}
 allowed|={v.ACTIVE/f'{stem}-rank{rank}.json' for rank in range(6) for stem in ('raw-resident-route','centered-attention-update1-backward','GPU-accum-update1-grouped-binding')}
 def audit(event,args):
  if event=='import':assert str(args[0]).split('.')[0] not in ('torch','triton','numpy','transformers','safetensors','pynvml')
  if event=='open' and isinstance(args[0],(str,bytes)):
   path=Path(os.fsdecode(args[0]));mode,flags=args[1:3]
   writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
   if writing:assert path in (OUTPUT,MD);return
   if path.is_relative_to(ROOT):assert path in allowed,'Only exact source and named retained small metadata'
 sys.addaudithook(audit)
 def read(path):
  nonlocal total
  path=Path(path);key=str(path)
  if key in files:return files[key]
  assert path in allowed and not path.is_symlink() and path.is_file()
  size=path.stat().st_size;assert size<=2<<20 and total+size<=8<<20
  raw=path.read_bytes();assert len(raw)==size;total+=size
  pins[key]=dict(path=key,bytes=size,sha256=hashlib.sha256(raw).hexdigest())
  files[key]=json.loads(raw) if path.suffix=='.json' else raw.decode()
  return files[key]
 def gate(name,condition):assert condition,name;gates.append(name)
 def reject(name,fn):
  before=len(writes)
  try:fn()
  except (ValueError,KeyError,AssertionError):assert len(writes)==before;negatives.append(name);return
  raise AssertionError('Accepted '+name)
 source=read(validator);proof=read(proof_path);proof_source=read(HERE/(PREFIX+'proof-v1.py'));read(HERE/(PREFIX+'design-v1.md'));read(Path(__file__))
 gate('frozen_validator_and_proof_identity',pins[str(validator)]['sha256']=='572935dd5896a0aea1b4138ce07eb511618da2b8a72e84f18571c6eb55f05768' and pins[str(proof_path)]['sha256']=='fb9bfe0b2dff4f0545dd5149fbd9e658a827a76edf5f0ef3a33dff00912203ce' and all(p.stat().st_mode&0o222==0 for p in (validator,proof_path,HERE/(PREFIX+'proof-v1.py'),HERE/(PREFIX+'design-v1.md'))))
 plan=read(v.AP);manifest=read(v.MF);policy=read(v.POLICY);receipt=read(v.JOB/'receipt.json');child=read(v.ACTIVE/'receipt.json');log=read(v.JOB/'log.txt')
 v.failure_gate(receipt,child,log,plan,manifest,pins)
 gate('exact_retained_outer_exit1_clean_child_exit0_contract',receipt['exit_code']==1 and child['exit_code']==0)
 controller=read(v.CONTROLLER);worker_source=read(v.WORKER)
 original=v.definition(controller,'verify_combined');changed=original.replace(v.BEFORE,v.AFTER,1)
 gate('only_expected_length_lookup_changes_whole_source_inverse',original.count(v.BEFORE)==1 and changed.count(v.AFTER)==1 and changed.replace(v.AFTER,v.BEFORE,1)==original)
 counts_scope={'require':v.require};exec(compile(v.definition(worker_source,'counts'),'<exact_frozen_count_provider>','exec'),counts_scope)
 gate('unchanged_count_provider_exact_admitted_SHA',pins[str(v.WORKER)]['sha256']==plan['source_sha256'][str(v.WORKER)])
 worker=types.SimpleNamespace(CAP=plan['two_buffer_prefetch']['raw_cap_bytes_per_rank'],counts=counts_scope['counts'],read=read,write=lambda path,value:writes.append(dict(path=str(path),value=value)))
 old=v.checker(controller,worker,policy,False);fixed=v.checker(controller,worker,policy,True)
 try:old['verify_combined'](v.ACTIVE,plan)
 except ValueError as error:gate('actual_original_exact_volume_failure_reproduced',str(error)=='Exact varying-length packing volume and every fill restoration' and writes==[])
 else:raise AssertionError('Original verifier unexpectedly passed')
 fixed['verify_combined'](v.ACTIVE,plan)
 gate('complete_corrected_actual_verifier_export_in_RAM_matches_proof',len(writes)==1 and writes[0]['path']==str(v.ACTIVE/'all-rank-combined-closure.json') and writes[0]['value']==proof['corrected_closure_in_memory'])
 result=read(v.ACTIVE/'result.json');all_lengths=[]
 gate('actual_result_fixed_policy_cohort_order_UUIDs',result['assignment']=='hardware_aware_fixed_policy' and result['placement_policy_sha256']==v.POLICY_SHA and result['numerical_cohort']=='large_SFT_fixed_hardware_aware_rank_placement_v1' and result['placement_orders_by_batch']==[b['order_by_rank'] for b in policy['batches']] and result['uuids']==plan['GPU_UUIDs'])
 for rank,report in enumerate(result['per_rank']):
  lengths=v.selected_lengths(report,rank,plan,policy);all_lengths.append(lengths)
  scope=read(v.ACTIVE/f'centered-attention-update1-backward-rank{rank}.json')['manual_attention_scopes'][0]
  volume=sum(old['packed_volume'](length) for length in lengths)
  assert volume==proof['per_rank'][rank]['selected_expected_volume']==scope['packing_ledger']['forward_packed_elements']==scope['packing_ledger']['backward_packed_elements']
  assert volume//2==scope['fused_ledger']['elements'] and scope['final_fill'] is scope['incoming_fill']
  group=read(v.ACTIVE/f'GPU-accum-update1-grouped-binding-rank{rank}.json')['stats']['reuse']
  assert group['methods_restored'] and group['source_guard_failures']==group['input_guard_misses']==0
  for step in range(7):
   bad=deepcopy(report);bad['rows'][step]['placement_witness']['original_example_index']=(bad['rows'][step]['placement_witness']['original_example_index']+1)%6
   reject(f'wrong_policy_witness_rank{rank}_row{step}',lambda bad=bad,rank=rank:v.selected_lengths(bad,rank,plan,policy))
 gate('all42_selected_witnesses_packing_fills_grouped_restoration',len(all_lengths)==6 and sum(map(len,all_lengths))==42)
 for index,batch in enumerate(plan['original_corpus']['batches']):
  assert sum(result['per_rank'][r]['rows'][index+1]['input_tokens'] for r in range(6))==batch['global_input_tokens']
  assert sum(result['per_rank'][r]['rows'][index+1]['target_tokens'] for r in range(6))==batch['global_target_tokens']
 gate('all6_global_batch_supervised_normalization_preserved',True)
 for field,value in (('exit_code',0),('exit_code',2),('timed_out',True),('resource_violation','host_memory'),('label','other_job'),('reason','other_failure')):
  bad=deepcopy(receipt);bad[field]=value;reject('outer_'+field+'_'+str(value),lambda bad=bad:v.failure_gate(bad,child,log,plan,manifest,pins))
 bad=deepcopy(child);bad['exit_code']=1;reject('failed_child',lambda:v.failure_gate(receipt,bad,log,plan,manifest,pins))
 reject('different_outer_exception',lambda:v.failure_gate(receipt,child,log+'OtherError\n',plan,manifest,pins))
 for path in (v.JOB/'receipt.json',v.JOB/'log.txt',v.ACTIVE/'receipt.json',v.AP,v.MF,v.POLICY):
  bad=deepcopy(pins);bad[str(path)]['sha256']='0'*64;reject('wrong_pin_'+path.name,lambda bad=bad:v.failure_gate(receipt,child,log,plan,manifest,bad))
 for field,value in (('global_target_tokens',1),('global_input_tokens',1),('batch_sha256','bad'),('profiled',True),('optimizer_step',5),('warmup',False)):
  bad=deepcopy(result['per_rank'][0]);bad['rows'][0][field]=value;reject('changed_objective_or_order_'+field,lambda bad=bad:v.selected_lengths(bad,0,plan,policy))
 mutations=[('packing_ledger','forward_pack_calls',1),('packing_ledger','backward_packed_elements',1),('fused_ledger','launches',1),('fused_ledger','elements',1),('fill_ledger','completed',1),('fill_ledger','restored',1),('scope','final_fill',False),('scope','native_class_unchanged',False)]
 key=str(v.ACTIVE/'centered-attention-update1-backward-rank0.json');saved=files[key]
 for family,field,value in mutations:
  bad=deepcopy(saved);scope=bad['manual_attention_scopes'][0];(scope if family=='scope' else scope[family])[field]=value;files[key]=bad
  reject('unchanged_predicate_'+family+'_'+field,lambda:fixed['verify_combined'](v.ACTIVE,plan));files[key]=saved
 gate('invalid_metadata_cannot_publish_any_new_closure',len(writes)==1)
 gate('published_proof_does_not_fake_closure_or_qualification',"worker.write" not in proof_source and "write=lambda path,value:captured.append" in proof_source and proof['outer_C0_failed_immutable'] and proof['source_archive_full_closure_passed'] is None and proof['terminal_finite_passed'] is None and all(value is False for value in proof['qualification'].values()))
 gate('no_framework_or_payload_or_archive_action',not any(n in sys.modules for n in ('torch','triton','numpy','transformers','safetensors','pynvml')))
 report=dict(schema='exact_placement_postcheck_recovery_validator_independent_source_review_v1',source_review_passed=True,blockers=[],gates=gates,negative_controls=negatives,validator=pins[str(validator)],proof=pins[str(proof_path)],reviewed_source_sha256={p:ref['sha256'] for p,ref in pins.items() if Path(p).suffix=='.py'},evidence=pins,
  scope='One exact retained failed outer postcheck, clean child and one expected-length lookup inverse. Full unchanged verifier on small retained metadata; actual closure export captured in RAM, never written to job.',
  outer_exit_code=1,child_exit_code=0,all42_policy_witnesses_verified=True,all_other_original_verifier_predicates_retained=True,
  source_archive_full_closure_passed=None,terminal_finite_passed=None,recovered_timing_qualified=False,qualification={k:False for k in proof['qualification']},
  actual_actions=dict(GPU_framework_calls=0,tensor_payload_bytes=0,archive_bytes=0,trace_bytes=0,job_artifact_writes=0),
  remaining_holds=['Root permit and reviewed recovery reader with exact failed-C0 gate at all three phase seams','Full source/archive/runtime/descriptor/released-lease closure','One terminal/local Adam6 finite payload pass under separate root cost','Matching control, numerical and training quality qualification'],
  resources=dict(CPU_affinity=[44],math_threads=1,CUDA_VISIBLE_DEVICES='',AS_bytes=512<<20,wall_seconds=time.monotonic()-started,wall_hard_seconds=60,source_metadata_bytes=total,preflight_read_bytes_upper_bound=128<<10,total_source_metadata_bytes_upper_bound=total+(128<<10),source_metadata_cap=8<<20,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),created_utc=datetime.now(timezone.utc).isoformat())
 assert report['resources']['total_source_metadata_bytes_upper_bound']<=8<<20
 assert not OUTPUT.exists() and not MD.exists()
 OUTPUT.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');OUTPUT.chmod(0o444)
 MD.write_text('Independent recovery validator source review PASS: '+str(len(gates))+' gates and '+str(len(negatives))+' focused negatives.\n\nThe original outer C0 remains exit1 and the child exit0. Exact receipt/log/AP/MF/policy identities bind one known packing postcheck failure; other failures are rejected. The complete original verifier changes only its rank-length lookup. All42 selected-example/global-objective witnesses, packing/fused volume, fill restoration and original raw/VJP/native cleanup predicates pass on bounded retained small metadata. The real corrected export is captured in RAM and exactly matches the frozen proof; no job artifact is written.\n\nFull source/archive/runtime/descriptor/released-lease closure and one terminal Adam6 finite pass remain separately held. No numerical, gain, quality or sustained promotion. No framework/GPU, archive, state payload or trace bytes read.\n')
 MD.chmod(0o444);Path(__file__).chmod(0o444)
 print(json.dumps(dict(passed=True,gates=len(gates),negatives=len(negatives),resources=report['resources'],outputs=[dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (Path(__file__),OUTPUT,MD)])))
if __name__=='__main__':main()
