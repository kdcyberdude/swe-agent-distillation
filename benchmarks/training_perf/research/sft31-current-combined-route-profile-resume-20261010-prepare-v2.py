"""Prepare held exact original-six combined profiler source; root owns admission."""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-combined-route-profile-resume-20261010-'
OLD='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
_spec=importlib.util.spec_from_file_location('held_combined_profile_prepare',HERE/(PREFIX+'worker-v2.py'))
worker=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(worker)


def ref(path):
    path=Path(path).resolve();data=path.read_bytes();return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def build(proof=None):
    path=HERE/(OLD+'prepare-integration-v4.json');plan=deepcopy(worker.read(path))
    label='sft31_current_combined_route_profile_original6_resume_20261010_v2'
    plan.update(schema='held_combined_route_original_six_profile_v2',prepared_utc=datetime.now(timezone.utc).isoformat(),job_label=label,
        combined_profile=worker.profile_configuration(),combined_profile_prerequisites=deepcopy(worker._profile_refs),
        expected_profile_counts=dict(productive_updates=6,profiled_rows_by_rank=[False,True,False,False,False,False,False],
            raw_gathers=827,async_gathers=413,private_VJPs=4900,training_protocol_joins=1654),
        declared_earned_field_changes=sorted(worker.EARNED_FIELD_CHANGES))
    route=worker.build_route(plan,None)
    tensor=route.namespace['training_source'](Path(plan['selected_worker_snapshot']).read_text(),'candidate')
    plan['source_check'].update(passed=proof is not None,proof=proof,executed_training_source_sha256=hashlib.sha256(tensor.encode()).hexdigest())
    plan['source_preparation_verification']['proof']=proof
    command=[str(worker.ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'controller-v2.py')),'--run','--plan',str(worker.APS['integration']),'--output','{output}']
    plan['held_commands']['controller']=command
    plan['held_commands']['child'][4]=str(worker.ENTRY);plan['held_commands']['child'][7]=str(worker.APS['integration'])
    plan['future_queue_schema'].update(label=label,command=command)
    plan['root_binding'].update(AP_path=str(worker.APS['integration']),MF_path=str(HERE/(PREFIX+'queue-manifest-integration-v2.json')),
        concrete_output=str(worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'worker'))
    plan['root_binding']['root_review_fields']['combined_profile_prerequisites']=deepcopy(worker._profile_refs)
    plan['root_binding']['AP_exact_source_registry']='AP=PREP with only default/dispatch/hold/source and six reviewed private switch admissions; add exact root_source_admission ref.'
    plan['future_queue_schema']['decision']='Diagnose all-six-rank combined Adam1 compute/P2P/FSDP/host critical paths with sparse hard-bounded instrumentation; no unprofiled performance qualification'
    registry=dict(plan['source_sha256']);registry[str(path)]=ref(path)['sha256']
    for value in worker._profile_refs.values():registry[value['path']]=value['sha256']
    for suffix in ('worker-v1.py','proof-v1.py','design-v1.md','worker-v2.py','controller-v2.py','prepare-v2.py','proof-v2.py','launch-proof-v2.py','design-v2.md'):
        value=ref(HERE/(PREFIX+suffix));registry[value['path']]=value['sha256']
    if proof is not None:
        registry[proof['path']]=proof['sha256']
        launch=ref(HERE/(PREFIX+'launch-proof-v2.json'));registry[launch['path']]=launch['sha256']
        plan['source_check']['physical_entry_proof']=launch
        plan['source_preparation_verification']['physical_entry_proof']=launch
    plan['source_sha256']=registry
    worker.validate_mount_transition(plan);worker.validate_profile_transition(plan)
    return plan


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if not args.prepare:print('{"default_off":true,"GPU_calls":0}');return
    path=HERE/(PREFIX+'proof-v2.json');proof=worker.read(path)
    worker.require(proof['passed'] and proof['framework_imports']==proof['GPU_calls']==0,'Physical entry, all-rank ready, diagnostic guard and export bounds source proof')
    launch=worker.read(HERE/(PREFIX+'launch-proof-v2.json'))
    worker.require(launch['passed'] and launch['framework_imports']==launch['GPU_calls']==0,'Physical main and exact earned-field source admission regression')
    target=worker.PREPS['integration'];worker.require(not target.exists(),'Frozen held profiler packet')
    worker.write(target,build(ref(path)));print(json.dumps(dict(default_off=True,dispatch_allowed=False,packet=ref(target))))


if __name__=='__main__':main()
