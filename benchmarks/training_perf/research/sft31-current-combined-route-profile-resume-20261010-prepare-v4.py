"""Held original-six native activity compatibility successor; no admission or dispatch."""
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-current-combined-route-profile-resume-20261010-'
_spec=importlib.util.spec_from_file_location('profile_native_activity_worker4',HERE/(PREFIX+'worker-v4.py'))
worker=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(worker)


def ref(path):
    path=Path(path).resolve();data=path.read_bytes();return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def build(proof=None):
    predecessor=HERE/(PREFIX+'prepare-integration-v3.json')
    worker.require(ref(predecessor)['sha256']=='9dd38da78fca6f7dd3e3e964961e3659b3e39e6b2557039f09249c7b975057e4','Frozen V3 native-filter failure control')
    plan=deepcopy(worker.read(predecessor));label='sft31_current_combined_route_profile_original6_resume_20261010_v4'
    plan.update(schema='held_combined_route_original_six_profile_v4',prepared_utc=datetime.now(timezone.utc).isoformat(),job_label=label)
    plan['combined_profile']=worker.profile_configuration(False);plan['combined_profile_prerequisites']=deepcopy(worker._profile_refs)
    ready=worker._ready.build_route(plan,None)
    original=ready.namespace['training_source'](Path(plan['selected_worker_snapshot']).read_text(),'candidate')
    changed,inverse=worker._v1.complete_update_source(original,worker._ready)
    worker.require(inverse['original_sha256']=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e','Exact original tensor/gradient/Adam/reset/sync source')
    plan['source_check']['executed_training_source_sha256']=hashlib.sha256(changed.encode()).hexdigest()
    if proof is not None:
        plan['source_check'].update(proof=proof,physical_entry_proof=proof)
        plan['source_preparation_verification'].update(proof=proof,physical_entry_proof=proof)
    plan['held_commands']['child'][4]=str(worker.ENTRY);plan['held_commands']['child'][7]=str(worker.APS['integration'])
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'controller-v4.py')),'--run','--plan',str(worker.APS['integration']),'--output','{output}']
    plan['held_commands']['controller']=command;plan['future_queue_schema'].update(label=label,command=command)
    plan['root_binding'].update(AP_path=str(worker.APS['integration']),MF_path=str(HERE/(PREFIX+'queue-manifest-integration-v4.json')),
        concrete_output=str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'worker'))
    registry=dict(plan['source_sha256'])
    suffixes=('worker-v3.py','controller-v3.py','prepare-v3.py','proof-v3.py','proof-v3.json','guide-v3.md','prepare-integration-v3.json','independent-review-v3.json',
        'worker-v4.py','controller-v4.py','prepare-v4.py','proof-v4.py','guide-v4.md',
        'activity-filter-CPU-compatibility-v1.py','activity-filter-CPU-compatibility-v1.json','activity-filter-CPU-compatibility-v1.md','activity-filter-CPU-compatibility-v1-cost.json')
    for suffix in suffixes:
        value=ref(HERE/(PREFIX+suffix));registry[value['path']]=value['sha256']
    compatibility=worker._mount_pinned(worker._compat_ref4)
    worker.require(compatibility['passed'] and compatibility['corrected_CPU']==worker._cpu4
        and compatibility['corrected_CUDA_static']==worker._cuda4 and compatibility['actual_ExperimentalConfig']['enable_cuda_sync_events'] is True,
        'Exact actual CPU parser/config plus static native CUDA namespace evidence')
    # Native CUDA-query caveat is retained; CPU45's observation is not a no-CUDA-query claim.
    worker.require(compatibility['strict_no_native_CUDA_query_compliance_passed'] is False,'Retain observed native device-query caveat')
    for path,record in compatibility['source_pins'].items():
        value=ref(path);worker.require(value['bytes']==record['bytes'] and value['sha256']==record['sha256'],'Exact demonstrated native activity source prerequisite '+path)
        registry[path]=value['sha256']
    if proof is not None:registry[proof['path']]=proof['sha256']
    plan['source_sha256']=registry
    worker.validate_mount_transition(plan);worker.validate_profile_transition(plan)
    return plan


if __name__=='__main__':
    record=worker.read(HERE/(PREFIX+'proof-v4.json'))
    worker.require(record['passed'] and record['framework_imports']==record['GPU_calls']==0,'Exact native activity/physical source proof')
    target=worker.PREPS['integration'];worker.require(not target.exists(),'Immutable V4 PREP')
    worker.write(target,build(ref(HERE/(PREFIX+'proof-v4.json'))));print(json.dumps(dict(default_off=True,dispatch_allowed=False,packet=ref(target))))
