"""Held Arm A source preparation; no admission, runtime read or dispatch."""
from copy import deepcopy
from datetime import datetime,timezone
import hashlib,importlib.util,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-placement-replay-combined-resume-20261011-'
spec=importlib.util.spec_from_file_location('held_combined_Arm_A_worker',HERE/(PREFIX+'worker-v1.py'))
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
def ref(path):
    path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def build(mode='integration',proof=None):
    worker.require(mode=='integration','Original-six Arm A only')
    plan=deepcopy(worker.read(worker.PRIOR_PREP))
    placement_path=HERE/(worker.PLACEMENT+'prepare-integration-v1.json')
    cache_path=HERE/(worker.CAC+'prepare-integration-v4.json')
    placement_plan=worker.read(placement_path);cache_plan=worker.read(cache_path)
    observation_path=HERE/(worker.CAC+'closed-observation-v1.json')
    worker.require(ref(observation_path)['sha256']=='6ef17a2eb811da0f3dc01292e48e5f7040a9ad3bb70f9ef8d62ec3fd54ad0935','Closed historical cache observation')
    observation=worker.read(observation_path)
    recovery='sft31-current-placement-postcheck-recovery-resume-20261011-'
    recovered={
        'placement_closed_source':dict(path=str(HERE/(recovery+'reader-source-closure-v1.json')),bytes=351659,sha256='4b442b42dd1b8ab1feb9b00286aa8ee080cc6eaf50983fea40ccea202c52ee2a'),
        'placement_closed_runtime':dict(path=str(HERE/(recovery+'reader-runtime-closure-v1.json')),bytes=96284,sha256='a1690270dd73b4bd1dcd225443458236a025597f0a71b346627e8cd046d2ce86'),
        'placement_finite_gate':dict(path=str(HERE/(recovery+'reader-finite-gate-v1.json')),bytes=6180,sha256='b2cb099c88e53c8160ccd514e69a4fd1cbf83cab616d67b15ae4d1110c969fad')}
    prerequisites=dict(ReadyV4_PREP=ref(worker.PRIOR_PREP),policy=worker.POLICY_REF,
        design=ref(HERE/'sft31-current-placement-replay-combination-resume-20261011-design-v1.md'),
        placement_PREP=ref(placement_path),placement_source_review=ref(HERE/(worker.PLACEMENT+'independent-review-v1.json')),
        CAC_PREP=ref(cache_path),CAC_source_review=ref(HERE/(worker.CAC+'independent-learner-review-v4-complete-provider-map-v1.json')),
        CAC_closed_observation=ref(observation_path),CAC_runtime=deepcopy(observation['runtime_closure']),
        CAC_finite=deepcopy(observation['fresh_tensor_integrity']),**recovered)
    label='sft31_current_placement_replay_combined_original6_resume_20261011_v1'
    plan.update(schema='default_off_fixed_placement_exact_input_replay_Arm_A_v1',prepared_utc=datetime.now(timezone.utc).isoformat(),job_label=label,
        hardware_aware_placement=worker.placement_contract(),placement_prerequisites=prerequisites,
        gate_up_base_cache=deepcopy(cache_plan['gate_up_base_cache']),gate_up_cache_prerequisites=deepcopy(worker._cache_refs),
        expected_cache_counts=worker.cache_counts(6),declared_earned_field_changes=sorted(worker.EARNED_FIELD_CHANGES))
    command=[str(worker.ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'controller-v1.py')),'--run','--plan',str(worker.APS[mode]),'--output','{output}']
    plan['future_queue_schema'].update(label=label,command=command)
    plan['held_commands']['controller']=command
    plan['held_commands']['child'][4]=str(worker.ENTRY);plan['held_commands']['child'][7]=str(worker.APS[mode])
    plan['root_binding'].update(AP_path=str(worker.APS[mode]),MF_path=str(HERE/(PREFIX+'queue-manifest-integration-v1.json')),
        concrete_output=str(worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'worker'),
        combination_scope='Arm A forward-P2P + fixed whole-example placement + exact gate/up replay; no backward-prefetch or precision change',
        numerical_cohort=worker._placement.COHORT,full_fit_unknown=True,quality_comparable_sustained_held=True)
    registry=dict(plan['source_sha256'])
    for prior,path in ((placement_plan,placement_path),(cache_plan,cache_path)):
        for name,digest in prior['source_sha256'].items():
            worker.require(name not in registry or registry[name]==digest,'Frozen ancestor registry pin agreement')
            registry[name]=digest
        registry[str(path)]=ref(path)['sha256']
    # Actual closure records are reviewed refs, not imports or archive payloads in the training registry.
    for key in ('design','placement_source_review','CAC_source_review','CAC_closed_observation'):
        value=prerequisites[key];registry[value['path']]=value['sha256']
    paths=[worker._place_worker,HERE/'sft31-current-placement-postcheck-recovery-resume-20261011-validator-v1.py',
        HERE/(worker.CAC+'worker-v4.py'),HERE/(worker.CAC+'controller-v4.py'),HERE/(worker.CAC+'prepare-v4.py')]
    paths += [HERE/(PREFIX+suffix) for suffix in ('candidate-v1.py','worker-v1.py','controller-v1.py','prepare-v1.py','source-proof-v1.py','guide-v1.md')]
    for path in paths:
        value=ref(path);worker.require(value['path'] not in registry or registry[value['path']]==value['sha256'],'Exact imported source closure');registry[value['path']]=value['sha256']
    if proof is not None:registry[proof['path']]=proof['sha256']
    plan['source_sha256']=registry
    plan['source_check'].update(passed=proof is not None,proof=proof,executed_training_source_sha256=None)
    plan['source_preparation_verification'].update(proof=proof,source_only=True,all_qualification_held=True)
    if proof is not None:plan['source_check']['executed_training_source_sha256']=worker.read(proof['path'])['executed_training_source_sha256']
    plan['hold_reason']='Arm A source only: independent review, exact-provider root admission, original-six reader, fresh fit/reduction cohort/finite/quality/comparable/sustained and dispatch held.'
    worker.validate_combined_transition(plan)
    return plan
if __name__=='__main__':print('{"default_off":true,"dispatch_allowed":false,"GPU_calls":0}')
