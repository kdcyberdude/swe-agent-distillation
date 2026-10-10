"""Held original-six cache learner; no admission, queue mutation or runtime."""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-gate-up-base-cache-resume-20261010-'
OLD='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
_spec=importlib.util.spec_from_file_location('held_exact_input_cache_learner',HERE/(PREFIX+'worker-v2.py'))
worker=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(worker)


def ref(path):
    path=Path(path).resolve();data=path.read_bytes()
    return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def build(mode='integration',proof=None):
    worker.require(mode=='integration','Original-six cache learner only')
    path=HERE/(OLD+'prepare-integration-v4.json')
    worker.require(ref(path)['sha256']=='45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320','Frozen Ready V4 original workload')
    plan=deepcopy(worker.read(path));label='sft31_current_gate_up_base_cache_integration_resume_20261010_v2'
    plan.update(schema='default_off_original_six_exact_input_gate_up_cache_learner_v2',
        prepared_utc=datetime.now(timezone.utc).isoformat(),job_label=label,
        gate_up_base_cache=dict(root_admitted=False,source_review_passed=False,layers=list(range(60)),
            roles=['gate_proj','up_proj'],cap_bytes_per_rank=11333468160,represented_input_equality=True,
            original_native_input_VJP=True,grouped_cached_pair_witness=True),
        gate_up_cache_prerequisites=deepcopy(worker._cache_refs),expected_cache_counts=worker.cache_counts(6),
        declared_earned_field_changes=sorted(worker.EARNED_FIELD_CHANGES))
    plan['source_check'].update(passed=proof is not None,proof=proof)
    component=worker._mount_pinned(worker._cache_refs['V2_ready_component_source_proof'])
    plan['source_check']['executed_training_source_sha256']=component['modes']['integration']['rendered']['tensor']['sha256']
    plan['source_preparation_verification']['proof']=proof
    command=[str(worker.ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'controller-v2.py')),
        '--run','--plan',str(worker.APS[mode]),'--output','{output}']
    plan['future_queue_schema'].update(label=label,command=command)
    plan['held_commands']['controller']=command
    plan['held_commands']['child'][4]=str(worker.ENTRY);plan['held_commands']['child'][7]=str(worker.APS[mode])
    plan['root_binding'].update(AP_path=str(worker.APS[mode]),MF_path=str(HERE/(PREFIX+'queue-manifest-integration-v2.json')),
        concrete_output=str(worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'worker'))
    registry=dict(plan['source_sha256']);registry[str(path)]=ref(path)['sha256']
    for value in worker._cache_refs.values():registry[value['path']]=value['sha256']
    for suffix in ('candidate-v1.py','binding-v2.py','proof-v1.py','proof-v2.py','guide-v2.md',
                   'worker-v2.py','controller-v2.py','prepare-v2.py','integration-proof-v2.py','integration-launch-proof-v2.py'):
        value=ref(HERE/(PREFIX+suffix));registry[value['path']]=value['sha256']
    if proof is not None:registry[proof['path']]=proof['sha256']
    launch=HERE/(PREFIX+'integration-launch-proof-v2.json')
    if launch.exists():registry[str(launch)]=ref(launch)['sha256']
    plan['source_sha256']=registry
    worker.validate_mount_transition(plan)
    worker.validate_cache_transition(plan)
    return plan


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if not args.prepare:print('{"default_off":true,"GPU_calls":0}');return
    path=HERE/(PREFIX+'integration-proof-v2.json');proof=worker.read(path)
    worker.require(proof['passed'] and all(proof['gates'].values()) and proof['framework_imports']==proof['GPU_calls']==0,
        'Full installed MLP, source-only guarded admission/entry and cache retirement proof')
    for mode,target in worker.PREPS.items():
        worker.require(not target.exists(),'Immutable held cache learner packet')
        worker.write(target,build(mode,ref(path)))
    print(json.dumps(dict(default_off=True,dispatch_allowed=False,packets=[str(path) for path in worker.PREPS.values()])))


if __name__=='__main__':main()
