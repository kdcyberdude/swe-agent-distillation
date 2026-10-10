"""Held original-six placement packet, complete retained imported registry."""
import hashlib,importlib.util,json
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-hardware-aware-placement-current-resume-20261011-'
spec=importlib.util.spec_from_file_location('held_current_placement_worker',HERE/(PREFIX+'worker-v1.py'))
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
def ref(path):
    raw=Path(path).read_bytes();return dict(path=str(Path(path).resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def build(mode='integration',proof=None):
    worker.require(mode=='integration','Original six only')
    worker.require(ref(worker.PRIOR_PREP)['sha256']==worker.PRIOR_PREP_SHA,'Frozen original ReadyV4')
    plan=deepcopy(worker.read(worker.PRIOR_PREP));label='sft31_current_hardware_aware_placement_original6_resume_20261011_v1'
    plan.update(schema='default_off_current_ReadyV4_hardware_aware_placement_v1',prepared_utc=datetime.now(timezone.utc).isoformat(),job_label=label,
        hardware_aware_placement=worker.placement_contract(),placement_prerequisites=dict(ReadyV4_PREP=ref(worker.PRIOR_PREP),policy=worker.POLICY_REF))
    plan['declared_earned_field_changes']=sorted(set(plan['declared_earned_field_changes'])|set(worker.NEW_FIELDS))
    command=[str(worker.ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'controller-v1.py')),'--run','--plan',str(worker.APS[mode]),'--output','{output}']
    plan['future_queue_schema'].update(label=label,command=command)
    plan['held_commands']['controller']=command;plan['held_commands']['child'][4]=str(worker.ENTRY);plan['held_commands']['child'][7]=str(worker.APS[mode])
    plan['root_binding'].update(AP_path=str(worker.APS[mode]),MF_path=str(HERE/(PREFIX+'queue-manifest-integration-v1.json')),
        concrete_output=str(worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'worker'))
    plan['root_binding']['fresh_matching_control']=dict(
        schema='held_fresh_unprofiled_ReadyV4_original_assignment_control_v1',default_off=True,dispatch_allowed=False,
        proposed_job_label='sft31_current_ReadyV4_placement_matching_control_original6_resume_20261011_v1',
        source_preparation=ref(worker.PRIOR_PREP),worker=ref(HERE/(worker.OLD+'worker-v4.py')),
        controller=ref(HERE/(worker.OLD+'controller-v4.py')),
        executed_training_source_sha256=plan['source_check']['executed_training_source_sha256'],
        original_global_batch_sha256=[b['sha256'] for b in plan['original_corpus']['batches']],
        assignment='original',GPU_UUIDs=deepcopy(plan['GPU_UUIDs']),budget=deepcopy(plan['budget']),
        productive_updates=6,productive_batch_indices=list(range(6)),original_rank_state_seed_checkpoint_Adam_preserved=True,
        metric_boundary=plan['sustained_runtime']['metric_boundary'],same_interval_board_energy_required=True,
        root_requires=['Fresh exact entry/AP/MF/job-label binding and source review','Released exclusive six UUID leases',
            'Successful source/runtime/fit/finite closure and matching interval accounting'],
        instrumented_V6_comparison_allowed=False,comparable_gain_held=True)
    registry=dict(plan['source_sha256'])
    paths=[worker.PRIOR_PREP,worker._placement.ROUTE,worker._placement.prior.POLICY,
        HERE/(worker._placement.OLD+'proof-v1.json'),HERE/(worker._placement.OLD+'training-route-proof-v1.py'),
        HERE/(worker._placement.OLD+'training-route-proof-v1.json'),HERE/(worker._placement.OLD+'training-route-preparation-v1.json'),
        HERE/(worker.OLD+'worker-v4.py'),HERE/(worker.OLD+'controller-v4.py'),HERE/(worker.OLD+'prepare-v4.py'),
        HERE/(worker.OLD+'proof-v4.py'),HERE/(worker.OLD+'proof-v4.json'),HERE/(worker.OLD+'independent-review-v4.json'),
        HERE/'sft31-current-gate-up-base-cache-resume-20261010-integration-proof-v3.py']
    paths += [HERE/(PREFIX+s) for s in ('candidate-v1.py','worker-v1.py','controller-v1.py','prepare-v1.py','proof-v1.py','guide-v1.md')]
    for path in paths:
        item=ref(path);worker.require(item['path'] not in registry or registry[item['path']]==item['sha256'],'Retained source pin agreement');registry[item['path']]=item['sha256']
    if proof is not None:registry[proof['path']]=proof['sha256']
    plan['source_sha256']=registry
    plan['source_check'].update(passed=proof is not None,proof=proof,executed_training_source_sha256=None)
    plan['source_preparation_verification']['proof']=proof
    if proof is not None:plan['source_check']['executed_training_source_sha256']=worker.read(proof['path'])['executed_training_source_sha256']
    plan['hold_reason']='Current placement source-only; independent review, complete-provider root admission, changed-assignment reader, numerical reduction cohort, fit and actual original-six closure held.'
    worker.validate_placement_transition(plan)
    return plan
if __name__=='__main__':print('{"default_off":true,"GPU_calls":0}')
