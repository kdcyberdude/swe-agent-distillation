"""Default-off metadata-only recovery for one exact failed placement postcheck."""
import ast,hashlib,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
LABEL='sft31_current_hardware_aware_placement_original6_resume_20261011_v1'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
ACTIVE=JOB/'worker/candidate'
PLACEMENT='sft31-current-hardware-aware-placement-current-resume-20261011-'
POLICY=HERE/'sft31-current-hardware-aware-placement-resume-20261010-policy-v1.json'
POLICY_SHA='c7313797267eca517798b518ad26474f53320757a3d7c935484d152a5fb01b31'
ROOT_RECEIPT_SHA='dbbba0c7bd46304f734f3a4ea7cd756fb9a27ef470505a5bc533627f53ee238d'
ROOT_LOG_SHA='1eb246cccc8f2cff46ecbab8a5b6def693584b058e72b461ad3bcff7d1a81b85'
CHILD_RECEIPT_SHA='05136e4c88649c903e710159ce7ceebe4086172e80b3414f041b7c190d5603f2'
AP=HERE/(PLACEMENT+'admitted-integration-v1.json')
AP_SHA='05a1fc61bfc2f62c6976979626a338123f710c3a75271dba27180380bf0d9c39'
MF=HERE/(PLACEMENT+'queue-manifest-integration-v1.json')
MF_SHA='d1171d00c81075d1c6d09d7d9c32851957ad21962b8dbd312ec49641e40d109b'
CONTROLLER=HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-controller-v1.py'
CONTROLLER_SHA='e82f0e3f87deabf17425da3352d9acca2636e28fe87c0ba3e868a3ee1b3f9447'
WORKER=HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-worker-v1.py'
BEFORE="        lengths = [batches[0]['per_rank'][rank]['input_tokens']] + [batches[(step - 1) % 6]['per_rank'][rank]['input_tokens'] for step in range(1, n + 1)]"
AFTER='        lengths = selected_lengths(report, rank, plan, policy)'
def require(ok,message):
 if not ok:raise ValueError(message)
def definition(source,name):
 node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
 return ast.get_source_segment(source,node)
def failure_gate(receipt,child,log,plan,manifest,pins):
 require(pins[str(JOB/'receipt.json')]['sha256']==ROOT_RECEIPT_SHA and pins[str(JOB/'log.txt')]['sha256']==ROOT_LOG_SHA
  and pins[str(ACTIVE/'receipt.json')]['sha256']==CHILD_RECEIPT_SHA and pins[str(AP)]['sha256']==AP_SHA
  and pins[str(MF)]['sha256']==MF_SHA and pins[str(POLICY)]['sha256']==POLICY_SHA,'One exact retained postcheck failure; no general failed-C0 waiver')
 require(receipt['label']==LABEL and receipt['exit_code']==1 and receipt['reason']=='completed'
  and not receipt.get('timed_out') and not receipt.get('resource_violation'),'Immutable outer C0 postcheck failure only')
 require(log.endswith('ValueError: Exact varying-length packing volume and every fill restoration\n')
  and child['exit_code']==0 and child['mode']=='candidate' and child['plan_SHA256']==AP_SHA,'Completed child and exact outer postcheck exception')
 require(plan['job_label']==LABEL and plan['sustained_runtime']['mode']=='integration' and plan['source_check']['executed_training_source_sha256']=='76e8496828b1a8efb177abf887457e15e738f8f64f5fa0a15696d9dc3dd50c47'
  and manifest['source_sha256']=={**plan['source_sha256'],str(AP):AP_SHA},'Exact admitted route/AP/MF source identities')
 require(receipt['command']==[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PLACEMENT+'controller-v1.py')),'--run','--plan',str(AP),'--output',str(JOB/'worker')]
  and child['command']==[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(HERE/(PLACEMENT+'worker-v1.py')),'--run','--plan',str(AP),'--mode','candidate','--output',str(ACTIVE)],'Exact retained controller/child commands')
def selected_lengths(report,rank,plan,policy):
 require(report['rank']==rank and len(report['rows'])==7 and len(policy['batches'])==6,'All42 warm/Adam1..6 rows retained')
 lengths=[]
 for step,row in enumerate(report['rows']):
  index=0 if step==0 else step-1;batch=policy['batches'][index];original=plan['original_corpus']['batches'][index]
  require(sorted(batch['order_by_rank'])==list(range(6)),'Intact whole-example rank bijection')
  ei=batch['order_by_rank'][rank];e=batch['examples'][ei]
  witness=dict(policy_sha256=POLICY_SHA,numerical_cohort='large_SFT_fixed_hardware_aware_rank_placement_v1',batch_index=index,rank=rank,original_example_index=ei,unchanged_global_batch_sha256=batch['unchanged_global_batch_sha256'])
  witness.update({k:e[k] for k in ('instance_id','input_tokens','target_tokens','loss_start','input_ids_sha256','supervised_positions_sha256','unchanged_example_sha256')})
  require(row['placement_witness']==witness and row['input_tokens']==e['input_tokens'] and row['target_tokens']==e['target_tokens'],'Actual selected example/input/supervised suffix witness on every row')
  require(row['repetition']==step and row['optimizer_step']==(1 if step==0 else step) and row['warmup']==(step==0) and not row['profiled']
   and row['batch_index']==index and row['batch_sha256']==batch['unchanged_global_batch_sha256']==original['sha256']
   and row['global_input_tokens']==batch['global_input_tokens']==original['global_input_tokens']
   and row['global_target_tokens']==batch['global_target_tokens']==original['global_target_tokens'],'Original warm/reset/Adam order and global objective on42 rows')
  lengths.append(e['input_tokens'])
 return lengths
def checker(controller_source,worker,policy,corrected):
 require(hashlib.sha256(controller_source.encode()).hexdigest()==CONTROLLER_SHA,'Exact failing controller source')
 code=definition(controller_source,'verify_combined');changed=code
 if corrected:
  require(code.count(BEFORE)==1,'One exact stale rank-length accounting seam');changed=code.replace(BEFORE,AFTER,1)
  require(changed.replace(AFTER,BEFORE,1)==code,'Whole validator inverse; every other predicate unchanged')
 scope=dict(require=require,math=math,worker=worker,policy=policy,selected_lengths=selected_lengths)
 exec(compile(definition(controller_source,'packed_volume')+'\n\n'+changed,str(CONTROLLER)+':postcheck_accounting_inverse_only','exec'),scope)
 return scope
if __name__=='__main__':print('{"default_off":true,"GPU_framework_payload_calls":0}')
