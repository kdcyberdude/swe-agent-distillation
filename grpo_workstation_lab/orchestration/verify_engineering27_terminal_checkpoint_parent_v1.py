"""Read-only full26B terminal/checkpoint verifier; default dry needs no export."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path.insert(0,str(G/'orchestration'))
import launch_genuine_K6_engineering27_restore_parent_v1 as restore
c,p=restore.c,restore.p
UNIT='grpo-lab-k6engineeringupdate26b.service'
INV='7a7f87fe84c24c579f81911c5cb3dc9e'
PID,START=399698,4097990


def saved_owner():
 owner=c.load(restore.update.O/'parent_owned_v1.json')
 c.require((owner['unit'],owner['invocation_id'],owner['main_pid'],owner['main_start_ticks'])==(UNIT,INV,PID,START),'Original full26B owner differs')
 return owner


def published_readout():
 owner=saved_owner();terminal=p.terminal_owned(p.Ops(),owner)
 manifest=restore.build(require_actual=True)
 packet=c.checked(restore.update.PACKET,restore.update.PACKET_SHA)
 state=c.load(restore.UPDATED/'training_state.json')
 c.require(state['source_sha256']==packet['source_sha256'] and state['runtime_contract']==packet['runtime_contract']
  and state['updates_completed']==1 and state['policy_version']=='engineering26-p1'
  and state['source_policy_version']=='base' and state['applied_prepared_sha256']==[packet['runtime_contract']['prepared_sha256']],
  'One complete immutable full26B update/checkpoint identity required')
 hardware=c.load(G/'inventory/hardware.json')['gpus'];rows=[];parity=None
 for rank,real in enumerate((22,22,22,22,21,21)):
  row=c.load(restore.UPDATED/f'update-rank{rank}.json')
  c.require(row['rank']==rank and row['local_rank']==rank and row['physical_index']==rank
   and row['gpu_uuid']==hardware[rank]['uuid'] and row['invocation_id']==INV
   and row['worker_cgroup'].strip().endswith('/'+UNIT)
   and row['optimizer_steps']==1 and row['adapter_sha256']==state['adapter_sha256']
   and row['source_sha256']==packet['source_sha256'] and row['runtime_contract']==packet['runtime_contract']
   and row['contract']==state['contract'] and row['rounds']==22 and row['real_segments']==real
   and len(row['losses'])==real and all(math.isfinite(loss) for loss in row['losses'])
   and math.isfinite(row['grad_norm']) and row['grad_norm']>0
   and row['frozen_base_sentinels'] and math.isfinite(row['backward_seconds']) and row['backward_seconds']>0,
   'Actual all6 complete130 backward/update receipt differs')
  c.require(p.Ops().start_ticks(row['worker_pid'])!=row['worker_start_ticks'],'Actual owned update worker remains alive')
  if parity is None:parity=row['parity']
  c.require(row['parity']==parity and parity['actions']==44754 and parity['segments']==130
   and parity['finite_scores'] is True and parity['canonical_matched_policy_qualified'] is False,
   'Same complete44754 raw action audit required on all6 ranks')
  rows.append({key:row[key] for key in ('rank','gpu_uuid','worker_pid','worker_start_ticks','rounds','real_segments','grad_norm','backward_seconds','allocator_peak_bytes','optimizer_steps')})
 c.require(len({row['worker_pid'] for row in rows})==6,'Six distinct actual update workers required')
 cpu=restore.validate_manifest_without_writing(manifest)
 code="""import json,sys
sys.path.insert(0,sys.argv[1])
import postupdate27_controls_v1 as controls
export=controls.export_identity()
import torch
assert not torch.cuda.is_initialized()
print(json.dumps(export))
"""
 result=subprocess.run([str(R/'benchmarks/.venv/bin/python'),'-c',code,str(G/'adapters')],capture_output=True,text=True,timeout=120,
  env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
 c.require(result.returncode==0,'Actual BF16 all220/nonzero export CPU check failed: '+result.stderr)
 export=json.loads(result.stdout)
 c.require(export['adapter_tensor_sha256']==state['adapter_sha256'],'Actual checked export/checkpoint bytes differ')
 terminal_after=p.terminal_owned(p.Ops(),owner)
 c.require(terminal_after==terminal,'Original terminal changed during checkpoint readout')
 pins=dict(manifest['source_sha256']);ops_extension=None
 ops_paths=[restore.update.O/name for name in ('parent_runtime_extension_decision_v1.json','parent_runtime_extension_actual_verified_v1.json')]
 if any(path.exists() for path in ops_paths):
  c.require(all(path.is_file() for path in ops_paths),'Both durable runtime-only amendment proofs required')
  decision,actual=[c.load(path) for path in ops_paths]
  c.require(decision['original_timeout_seconds']==5500 and decision['new_total_timeout_seconds']==7800
   and decision['original_full130_scope_preserved'] is True
   and decision['user_deadline_extension_approval_received'] is False
   and actual['same_original_owner'] is True and actual['all_live_source_pins_unchanged'] is True
   and actual['new_total_timeout_seconds']==7800 and actual['original_lease_timeout_preserved']==5500
   and all(actual['after_owner'][key]==owner[key] for key in ('unit','invocation_id','main_pid','main_start_ticks','control_group')),
   'Supplemental runtime-only proof must preserve source/scope/owner and original user deadline')
  for relative,digest in actual['source_and_raw_proofs'].items():
   c.require(p.sha(R/relative)==digest,'Runtime-only proof original immutable artifact changed')
  for path in ops_paths:pins[str(path.relative_to(R))]=p.sha(path)
  ops_extension={'original_timeout_seconds':5500,'effective_timeout_seconds':7800,
   'original_user_deadline':decision['original_user_deadline'],
   'user_deadline_extension_approval_received':False,'source_and_training_scope_unchanged':True,
   'proofs':[{'path':str(path),'sha256':p.sha(path)} for path in ops_paths]}
 for path in (Path(__file__),restore.update.O/'unit.log',restore.update.O/'parent_owned_v1.json'):
  pins[str(path.relative_to(R))]=p.sha(path)
 return {'kind':'actual_genuine_K6_engineering27_update_export_CPU_terminal_readout_v1',
  'status':'actual_all6_full130_one_update_export_and_terminal_verified_restore_pending',
  'original_owner':owner,'actual_terminal':terminal,'actual_published_restore_CPU_preflight':cpu,
  'supplemental_operations_runtime_only_amendment':ops_extension,
  'actual_checked_export':export,'ranks':rows,'source_sha256':pins,
  'actions':44754,'segments':130,'world_size':6,'rounds':22,'optimizer_steps':1,
  'canonical_matched_policy_qualified':False,'learner_serving_density_equivalence_qualified':False,
  'strict_actor_learner_parity_passed':parity['strict_actor_learner_parity_passed'],
  'actual_optimizer_tensor_step_and_RNG_restore_verified':False,
  'actual_all6_zero_extra_step_resume_verified':False,'CUDA_initialized':False,
  'saved_rank_state_hashes_verified_by_CPU_preflight':True,
  'GPU_stop_launch_property_or_lease_actions':False}


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--verify-published',action='store_true');parser.add_argument('--output',type=Path)
 args=parser.parse_args()
 if not args.verify_published:
  c.require(args.output is None,'Default dry writes nothing')
  manifest=restore.build(require_actual=False);owner=saved_owner()
  print(json.dumps({'status':'CPU_frozen_full26B_restore27_default_dry_pass','launch_admitted':False,
   'actual_export_terminal_verification_pending':True,'original_owner_invocation':owner['invocation_id'],
   'restore_id':manifest['id'],'optimizer_steps':0,'frozen_update_source_count':len(c.load(restore.update.PACKET)['source_sha256'])}));return
 row=published_readout()
 if args.output:
  path=args.output.resolve();c.require(path.parent==G/'reports','Root readout output must be under reports')
  p.create(path,row)
  print(json.dumps({'readout_path':str(path),'sha256':p.sha(path),'status':row['status'],'lease_reconciliation_pending':True}));return
 print(json.dumps(row))


if __name__=='__main__':main()
