"""Staged actual full26B update/restore readout; never launches or stops work."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path.insert(0,str(G/'orchestration'))
import verify_engineering27_terminal_checkpoint_parent_v1 as update_check
restore=update_check.restore;c,p=restore.c,restore.p


def pending(stage):
 restore.build(require_actual=False)
 update_paths=[restore.UPDATED/name for name in ('training_state.json','adapter_model.safetensors','adapter_config.json','adapter_manifest.json')]
 update_paths.extend(restore.UPDATED/f'{name}-rank{rank}.{suffix}' for rank in range(6) for name,suffix in (('update','json'),('optimizer','pt'),('rng','pt')))
 missing=[str(path) for path in update_paths if not path.is_file()]
 if missing:return {'status':'pending','stage':stage,'reason':'full26B published checkpoint not yet complete','missing_files':len(missing),'actual_proof_created':False}
 if (restore.update.O/'updated.partial').exists():return {'status':'pending','stage':stage,'reason':'update publication remains partial','actual_proof_created':False}
 owner=update_check.saved_owner()
 if p.Ops().show(owner['unit']).get('ActiveState') in ('active','activating'):
  return {'status':'pending','stage':stage,'reason':'original full26B invocation still active','actual_proof_created':False}
 if stage=='cycle':
  paths=[restore.O/'manifest.json',restore.O/'parent_owned_v1.json',restore.O/'parent_admission_v1.json',*(restore.O/f'rank_{rank}_result.json' for rank in range(6))]
  if any(not path.is_file() for path in paths):return {'status':'pending','stage':stage,'reason':'all6 zero-step restore27 results not yet complete','actual_proof_created':False}
  resume_owner=c.load(restore.O/'parent_owned_v1.json')
  if p.Ops().show(resume_owner['unit']).get('ActiveState') in ('active','activating'):
   return {'status':'pending','stage':stage,'reason':'original restore27 invocation still active','actual_proof_created':False}
 return None


def cycle_readout(update):
 manifest=c.load(restore.O/'manifest.json');owner=c.load(restore.O/'parent_owned_v1.json')
 c.require(manifest['id']=='K6ENGINEERINGRESTOREONLY27' and manifest['unit']=='grpo-lab-k6engineeringrestoreonly27.service'
  and owner['unit']==manifest['unit'] and owner['main_pid']>1 and owner['main_start_ticks']>0
  and re.fullmatch('[0-9a-f]{32}',owner['invocation_id']),'Exact original restore27 owner/namespace required')
 terminal=p.terminal_owned(p.Ops(),owner);mh=p.sha(restore.O/'manifest.json')
 admission=c.load(restore.O/'parent_admission_v1.json')
 c.require(admission['root_authorized_once'] is True and admission['manifest_sha256']==mh
  and admission['root_zero_step_restore_only'] is True and manifest['optimizer_steps']==0
  and manifest['optimizer_admission'] is False and manifest['canonical_matched_policy_qualified'] is False,
  'Original exact zero-step restore admission differs')
 c.verify_pins(manifest['source_sha256'])
 expected=restore.build(require_actual=True)
 c.require(manifest['source_sha256']==expected['source_sha256'] and manifest['command']==expected['command']
  and manifest['update_dir']==str(restore.UPDATED),'Actual restore manifest/input/source differs from frozen launcher')
 state=c.load(restore.UPDATED/'training_state.json')
 prepared=Path(manifest['prepared_rollouts']);first=c.load(prepared)[0]['segments'][0]
 evaluation={'prepared_rollout_index':0,'segment_index':0,'full_segment':True,
  'input_ids_sha256':hashlib.sha256(json.dumps(first['input_ids']).encode()).hexdigest(),
  'action_mask_sha256':hashlib.sha256(json.dumps(first['action_mask']).encode()).hexdigest()}
 hardware=c.load(G/'inventory/hardware.json')['gpus'];rows=[];pins={**update['source_sha256'],**manifest['source_sha256']}
 for rank in range(6):
  path=restore.O/f'rank_{rank}_result.json';row=c.load(path);opt=row['optimizer_state']
  scores=row['sampled_action_scores']
  c.require(row['rank']==rank and row['cuda_local_rank']==rank and row['uuid']==hardware[rank]['uuid']
   and row['invocation_id']==owner['invocation_id'] and row['manifest_sha256']==mh
   and row['source_sha256']==manifest['source_sha256']
   and row['status']=='restore_only_full_genuine_segment_complete'
   and row['optimizer_steps']==0 and row['optimizer_admission'] is False
   and row['updates_completed_unchanged']==1 and row['adapter_sha256']==state['adapter_sha256']
   and row['consumed_prepared_sha256']==state['applied_prepared_sha256'][0]
   and row['CPU_CUDA_RNG_exact'] is True and row['exported_vs_restored_scores_exact'] is True
   and opt['tensor_count']>0 and re.fullmatch('[0-9a-f]{64}',opt['sha256'])
   and opt['optimizer_step_values'] and set(opt['optimizer_step_values'])=={1.}
   and row['evaluation_source']==evaluation and row['input_tokens']==len(first['input_ids'])
   and row['sampled_actions']==sum(first['action_mask'])==len(scores)
   and all(math.isfinite(score) for score in scores)
   and math.isfinite(row['selected_negative_log_likelihood'])
   and math.isfinite(row['elapsed_seconds']) and row['elapsed_seconds']>0,
   'Actual all6 saved optimizer step1/RNG/exact first-segment zero-step restore proof failed')
  c.require(p.Ops().start_ticks(row['worker_pid'])!=row['worker_start_ticks'],'Actual original restore worker remains alive')
  rows.append({'rank':rank,'gpu_uuid':row['uuid'],'worker_pid':row['worker_pid'],
   'saved_optimizer_tensor_count':opt['tensor_count'],'saved_optimizer_step_values':[1.],
   'CPU_CUDA_RNG_exact':True,'exported_vs_restored_scores_exact':True,
   'evaluation_input_tokens':row['input_tokens'],'evaluation_action_scores':len(scores),
   'extra_optimizer_steps':0,'elapsed_seconds':row['elapsed_seconds']})
  pins[str(path.relative_to(R))]=p.sha(path)
 c.require(len({row['worker_pid'] for row in rows})==6,'Six distinct actual restore workers required')
 for path in (Path(__file__),Path(update_check.__file__),restore.O/'manifest.json',restore.O/'parent_owned_v1.json',restore.O/'parent_admission_v1.json',restore.O/'unit.log',restore.O/'parent_actual_published_restore_CPU_preflight_v1.json'):
  pins[str(path.relative_to(R))]=p.sha(path)
 c.require(p.terminal_owned(p.Ops(),owner)==terminal,'Original restore terminal changed during readout')
 return {'kind':'actual_genuine_K6_engineering27_cycle_verified_v1','status':'actual_full130_K6_one_update_export_all6_zero_step_restore_verified',
  'source_sha256':pins,'actions':44754,'segments':130,'world_size':6,'optimizer_steps':1,
  'restore_extra_optimizer_steps':0,'actual_all6_zero_step_restore_verified':True,
  'actual_all6_saved_optimizer_step1_and_RNG_exact':True,
  'actual_checked_export':update['actual_checked_export'],'actual_update_ranks':update['ranks'],
  'original_update_owner':update['original_owner'],'actual_update_terminal':update['actual_terminal'],
  'original_restore_owner':owner,'actual_restore_terminal':terminal,'actual_restore_ranks':rows,
  'source_bound_frozen_base_checks_reached_in_all6_update_receipts':True,
  'saved_rank_state_hashes_verified_by_CPU_preflight':True,
  'evaluation_scope':'Each rank: exact exported versus fully restored scores on original trajectory0 segment0 only; not all130 updated-policy scores',
  'canonical_matched_policy_qualified':False,'learner_serving_density_equivalence_qualified':False,
  'strict_actor_learner_parity_passed':update['strict_actor_learner_parity_passed'],
  'supplemental_operations_runtime_only_amendment':update['supplemental_operations_runtime_only_amendment'],
  'CUDA_initialized':False,'GPU_launch_stop_property_lease_or_registry_actions':False}


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--stage',choices=('update','cycle'),default='cycle');parser.add_argument('--report',type=Path)
 args=parser.parse_args();wait=pending(args.stage)
 if wait:print(json.dumps(wait));return
 update=update_check.published_readout()
 archived=restore.update.O/'parent_runtime_dropin_applied_v1.conf'
 if archived.exists():
  decision=c.load(restore.update.O/'parent_runtime_extension_decision_v1.json')
  c.require(p.sha(archived)==decision['drop_in_sha256'],'Archived exact applied runtime-only drop-in differs')
  update['source_sha256'][str(archived.relative_to(R))]=p.sha(archived)
  update['supplemental_operations_runtime_only_amendment']['archived_drop_in']={'path':str(archived),'sha256':p.sha(archived)}
 row=update if args.stage=='update' else cycle_readout(update)
 row['source_sha256'][str(Path(__file__).relative_to(R))]=p.sha(Path(__file__))
 scalar={key:row[key] for key in ('status','actions','segments','world_size','optimizer_steps','canonical_matched_policy_qualified','strict_actor_learner_parity_passed','CUDA_initialized')}
 if args.stage=='cycle':scalar.update(extra_optimizer_steps=0,all6_saved_step1_RNG_exact=True,all6_zero_step_restore_verified=True)
 if args.report:
  report=args.report.resolve();c.require(report.parent==G/'reports','Actual report must be create-only under reports')
  p.create(report,row);scalar.update(report_path=str(report),report_sha256=p.sha(report))
 else:scalar['actual_proof_created']=False
 print(json.dumps(scalar))


if __name__=='__main__':main()
