"""V3 complete demonstrated source closure; no root admission/dispatch."""
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-current-combined-route-profile-resume-20261010-'
_spec=importlib.util.spec_from_file_location('profile_complete_registry_worker3',HERE/(PREFIX+'worker-v3.py'))
worker=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(worker)


def ref(path):
    path=Path(path).resolve();data=path.read_bytes();return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def build(proof=None):
    predecessor=HERE/(PREFIX+'prepare-integration-v2.json')
    worker.require(ref(predecessor)['sha256']=='a71c17601f16710bb15a6e63f480dca72bc1f73143ba2ab1b0726c8241d9373a','Frozen V2 prepared control')
    plan=deepcopy(worker.read(predecessor));label='sft31_current_combined_route_profile_original6_resume_20261010_v3'
    plan.update(schema='held_combined_route_original_six_profile_v3',prepared_utc=datetime.now(timezone.utc).isoformat(),job_label=label)
    if proof is not None:
        plan['source_check'].update(proof=proof,physical_entry_proof=proof)
        plan['source_preparation_verification'].update(proof=proof,physical_entry_proof=proof)
    plan['held_commands']['child'][4]=str(worker.ENTRY);plan['held_commands']['child'][7]=str(worker.APS['integration'])
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'controller-v3.py')),'--run','--plan',str(worker.APS['integration']),'--output','{output}']
    plan['held_commands']['controller']=command;plan['future_queue_schema'].update(label=label,command=command)
    plan['root_binding'].update(AP_path=str(worker.APS['integration']),MF_path=str(HERE/(PREFIX+'queue-manifest-integration-v3.json')),
        concrete_output=str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'worker'))
    registry=dict(plan['source_sha256'])
    for suffix in ('proof-v2.json','launch-proof-v2.json'):
        record=worker.read(HERE/(PREFIX+suffix))
        worker.require(record['passed'],'Retained V2 source-only callback/entry evidence')
        for path,digest in record['reviewed_source_sha256'].items():
            if Path(path).is_relative_to(ROOT):
                worker.require(ref(path)['sha256']==digest,'Exact demonstrated source proof input '+path)
                registry[path]=digest
    suffixes=('worker-v2.py','controller-v2.py','prepare-v2.py','proof-v2.py','proof-v2.json','launch-proof-v2.py','launch-proof-v2.json',
        'design-v2.md','prepare-integration-v2.json','independent-review-v2.json',
        'worker-v3.py','controller-v3.py','prepare-v3.py','proof-v3.py','guide-v3.md')
    for suffix in suffixes:
        value=ref(HERE/(PREFIX+suffix));registry[value['path']]=value['sha256']
    if proof is not None:registry[proof['path']]=proof['sha256']
    plan['source_sha256']=registry
    worker.validate_mount_transition(plan);worker.validate_profile_transition(plan)
    return plan


if __name__=='__main__':
    record=worker.read(HERE/(PREFIX+'proof-v3.json'))
    worker.require(record['passed'] and record['framework_imports']==record['GPU_calls']==0,'V3 registry/inverse/physical entry source proof')
    target=worker.PREPS['integration'];worker.require(not target.exists(),'Immutable V3 PREP')
    worker.write(target,build(ref(HERE/(PREFIX+'proof-v3.json'))));print(json.dumps(dict(default_off=True,dispatch_allowed=False,packet=ref(target))))
