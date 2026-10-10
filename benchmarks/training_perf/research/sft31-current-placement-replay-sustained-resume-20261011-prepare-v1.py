"""Default-off source preparation only; root owns sustained admission and dispatch."""
from copy import deepcopy
from datetime import datetime,timezone
import hashlib,importlib.util,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-placement-replay-sustained-resume-20261011-'
spec=importlib.util.spec_from_file_location('held_placement_replay_sustained_worker',HERE/(PREFIX+'worker-v1.py'))
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
def ref(path):
    path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def build(mode='sustained',proof=None):
    worker.require(mode=='sustained','Only held original-cohort sustained successor')
    worker.require(ref(worker.PRIOR_PREP)['sha256']==worker.PRIOR_PREP_SHA,'Exact protected Ready sustained ancestor')
    plan=deepcopy(worker.read(worker.PRIOR_PREP))
    prior_path=HERE/(worker.PRIOR_PREFIX+'prepare-integration-v1.json')
    worker.require(ref(prior_path)['sha256']=='5aeec6a54b2085cccdac5d6d8a89776134271274ea86342cd661d6d425f10900','Exact closed original-six source PREP')
    prior=worker.read(prior_path)
    for key in worker.NEW_FIELDS:plan[key]=deepcopy(prior[key])
    plan['placement_prerequisites']=worker.placement_prerequisites()
    plan['expected_cache_counts']=worker.cache_count_contract()
    label='sft31_current_placement_replay_sustained_resume_20261011_v1'
    plan.update(schema='default_off_fixed_placement_exact_replay_sustained_v1',prepared_utc=datetime.now(timezone.utc).isoformat(),
        job_label=label,declared_earned_field_changes=sorted(worker.EARNED_FIELD_CHANGES))
    command=[str(worker.ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'controller-v1.py')),'--run','--plan',str(worker.APS[mode]),'--output','{output}']
    plan['future_queue_schema'].update(label=label,command=command,held_on='Exact closed combined original-six root prerequisite; current source review/admission/UUID/leases and separate sustained reader')
    plan['held_commands']['controller']=command
    plan['held_commands']['child'][4]=str(worker.ENTRY);plan['held_commands']['child'][7]=str(worker.APS[mode])
    plan['root_binding'].update(AP_path=str(worker.APS[mode]),MF_path=str(HERE/(PREFIX+'queue-manifest-sustained-v1.json')),
        concrete_output=str(worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'worker'),
        combination_scope='Exact original Arm A tensor; cyclic fixed placement+gate/up replay, first coordinated complete update after600s; fit/quality unknown',
        numerical_cohort=worker._placement.COHORT,all_qualification_held=True,
        integration_PREP_path=str(worker.PREPS['integration']),
        integration_prerequisite_schema='root_actual_sustained_integration_prerequisite_v2')
    plan['root_binding']['root_review_fields'].update(placement_prerequisites=deepcopy(plan['placement_prerequisites']),gate_up_cache_prerequisites=deepcopy(plan['gate_up_cache_prerequisites']))
    registry=dict(plan['source_sha256'])
    for name,digest in prior['source_sha256'].items():
        worker.require(name not in registry or registry[name]==digest,'Immutable source union');registry[name]=digest
    for path in (worker.PRIOR_PREP,prior_path):registry[str(path)]=ref(path)['sha256']
    fixture=ref(HERE/'sft31-current-MLP-base-output-cache-resume-20261010-proof-v1.py');registry[fixture['path']]=fixture['sha256']
    for suffix in ('candidate-v1.py','worker-v1.py','controller-v1.py','prepare-v1.py','source-proof-v1.py','guide-v1.md'):
        item=ref(HERE/(PREFIX+suffix));registry[item['path']]=item['sha256']
    if proof is not None:registry[proof['path']]=proof['sha256']
    plan['source_sha256']=registry
    plan['source_check'].update(passed=proof is not None,proof=proof,executed_training_source_sha256='d18417a5fa13bce5bb33f3552c71cd3270ee705f85c737b9a5cecd3fbbda7347',
        fresh_actual_Adam6_required=False,fresh_root_original6_prerequisite_required=True)
    plan['source_preparation_verification'].update(proof=proof,source_only=True,all_qualification_held=True)
    plan['hold_reason']='Source only: exact original-six closure identity, independent review/root admission/current leases, actual sustained cache fit/finite/quality/comparison and dispatch held.'
    worker.validate_combined_transition(plan)
    return plan
if __name__=='__main__':print('{"default_off":true,"dispatch_allowed":false,"GPU_calls":0}')
