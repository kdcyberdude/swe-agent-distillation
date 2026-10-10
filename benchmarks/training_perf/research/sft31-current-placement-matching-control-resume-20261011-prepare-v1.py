"""Fresh unprofiled original-assignment control, held pending root admission."""
import hashlib,importlib.util,json
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-placement-matching-control-resume-20261011-'
PLACEMENT='sft31-current-hardware-aware-placement-current-resume-20261011-'
spec=importlib.util.spec_from_file_location('held_exact_matching_worker',HERE/(PREFIX+'worker-v1.py'))
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
PRIOR=HERE/(worker.OLD+'prepare-integration-v4.json')
PRIOR_SHA='45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320'
LABEL='sft31_current_placement_matching_control_original6_resume_20261011_v1'
def ref(path):
 p=Path(path).resolve();raw=p.read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def build(proof=None):
 worker.require(ref(PRIOR)['sha256']==PRIOR_SHA,'Exact current ReadyV4 protected plan')
 plan=deepcopy(worker.read(PRIOR))
 plan.update(schema='default_off_fresh_ReadyV4_original_assignment_matching_control_v1',prepared_utc=datetime.now(timezone.utc).isoformat(),job_label=LABEL)
 command=[str(worker.ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'controller-v1.py')),'--run','--plan',str(worker.APS['integration']),'--output','{output}']
 plan['future_queue_schema'].update(label=LABEL,command=command,decision='Fresh unprofiled original-assignment original-six matching control for placement; no qualification promotion')
 plan['held_commands']['controller']=command;plan['held_commands']['child'][4]=str(worker.ENTRY);plan['held_commands']['child'][7]=str(worker.APS['integration'])
 plan['root_binding'].update(AP_path=str(worker.APS['integration']),MF_path=str(HERE/(PREFIX+'queue-manifest-integration-v1.json')),concrete_output=str(worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL/'worker'))
 plan['root_binding']['matching_control']=dict(assignment='original',unprofiled=True,cache_enabled=False,backward_prefetch_enabled=False,
  placement_preparation=ref(HERE/(PLACEMENT+'prepare-integration-v1.json')),placement_source_review=ref(HERE/(PLACEMENT+'independent-review-v1.json')),
  original_global_batch_sha256=[b['sha256'] for b in plan['original_corpus']['batches']],original_rank_seed_state_reset_Adam_checkpoint_preserved=True,
  productive_updates=6,productive_batch_indices=list(range(6)),same_GPU_UUIDs_and_resource_budget_required=True,
  metric_boundary=plan['sustained_runtime']['metric_boundary'],same_interval_board_energy_required=True,
  instrumented_V6_comparison_allowed=False,all_qualification_held=True,actual_matching_control_held=True)
 registry=dict(plan['source_sha256'])
 paths=[PRIOR,HERE/(PLACEMENT+'prepare-integration-v1.json'),HERE/(PLACEMENT+'independent-review-v1.json'),
  HERE/'sft31-current-gate-up-base-cache-resume-20261010-integration-proof-v3.py']
 paths += [HERE/(worker.OLD+n) for n in ('worker-v4.py','controller-v4.py','prepare-v4.py','proof-v4.py','proof-v4.json','independent-review-v4.json')]
 paths += [HERE/(PREFIX+n) for n in ('worker-v1.py','controller-v1.py','prepare-v1.py','proof-v1.py','guide-v1.md')]
 for path in paths:
  r=ref(path);worker.require(r['path'] not in registry or registry[r['path']]==r['sha256'],'Frozen inherited provider exact');registry[r['path']]=r['sha256']
 if proof is not None:registry[proof['path']]=proof['sha256']
 plan['source_sha256']=registry
 plan['source_check'].update(passed=proof is not None,proof=proof,executed_training_source_sha256='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e',fresh_actual_Adam6_required=True)
 plan['source_preparation_verification'].update(proof=proof,source_only=True,all_qualification_held=True)
 plan['hold_reason']='Fresh unprofiled matching control; independent source review, root helper/AP/MF/admission/leases and original-six runtime/finite reader closure held. No comparable gain or600s claim.'
 return plan
if __name__=='__main__':print('{"default_off":true,"GPU_calls":0,"dispatch_allowed":false}')
