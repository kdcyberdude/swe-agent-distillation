"""Materialize only seed4 from its frozen skeleton and earned root prefix4."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_base_epoch_next_supervisor_v4_resume_20261008 as supervisor


def descriptor(path):
    path=Path(path).resolve()
    return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def save(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
    return descriptor(path)


def main():
    prefix='grpo31-base-epoch-group-seed4-resume-20261008'
    old_paths=[HERE/(prefix+'-'+suffix+'.json') for suffix in
        ('preparation-skeleton-v3','manifest-preparation-skeleton-v3','readout-preparation-skeleton-v3')]
    gpu,mf,cpu=[json.loads(path.read_text()) for path in old_paths]
    group_path=HERE/'grpo31-base-remaining-prefix4-resume-20261008-result-v2.json'
    authority_path=HERE/'grpo31-base-remaining-prefix4-resume-20261008-root-source-admission-v2.json'
    prior=descriptor(group_path);prior['source_admission']=descriptor(authority_path)
    if prior['sha256']!='8ea85d9745f923995b62583567682fa878af1f8368ebc7449f713e0b1a7c8dc0':
        raise ValueError('Exact root-earned prefix4 required')
    if prior['source_admission']['sha256']!='e8cfedd13bf8820b8962d4ad319fdc3c95190f2b3838b63c377d272f989d8e7d':
        raise ValueError('Exact root prefix4 authority required')
    group=json.loads(group_path.read_text());rewards=[row['reward'] for row in group['episodes']]
    if group['completed_attempts']!=4 or group['pending_attempts']!=2 or group['records'] is not None:
        raise ValueError('Original real completed4 partial prefix required')
    source={**gpu['source_sha256'],**{str(path.resolve()):descriptor(path)['sha256'] for path in
        (*old_paths,group_path,authority_path,Path(__file__))}}
    policy=('Materialized from frozen skeleton-v3 with exact root-earned prefix4 and its unchanged real rewards. '
        'Original seed4/2026092904, task/objective/math/lifetimes/resources and distinct owner epochs retained. '
        'Root alone admits GPU actual-v5/job-v5 and CPU actual-v7; actual manifest preserves held True/False flags and adds only dispatch_allowed=True.')
    gpu.update(prior_partial_group=prior,original_completed_rewards_not_repaired=rewards,completed_attempts_reused=4,
        pending_prerequisite_before_dispatch='NONE_ACTUAL_ROOT_ADMITTED_COMPLETED4_PREFIX',source_sha256=source,
        held_skeleton_materialization_policy=policy,frozen_skeleton_predecessor=descriptor(old_paths[0]))
    supervisor.prepared(4)['partial_gate'](gpu)
    gpu_desc=save(HERE/(prefix+'-preparation-v4.json'),gpu)
    mf.update(source_sha256={**source,gpu_desc['path']:gpu_desc['sha256']},
        held_skeleton_materialization_policy=policy,frozen_skeleton_predecessor=descriptor(old_paths[1]))
    mf_desc=save(HERE/(prefix+'-manifest-preparation-v4.json'),mf)
    cpu.update(prior_partial_group=prior,source_sha256={**cpu['source_sha256'],**source,
        gpu_desc['path']:gpu_desc['sha256'],mf_desc['path']:mf_desc['sha256']},
        original_GPU_preparation_unchanged=gpu_desc,held_skeleton_materialization_policy=policy,
        frozen_skeleton_predecessor=descriptor(old_paths[2]))
    cpu_desc=save(HERE/(prefix+'-readout-preparation-v6.json'),cpu)
    print(json.dumps({'GPU_preparation':gpu_desc,'manifest_preparation':mf_desc,'CPU_preparation':cpu_desc,
        'actual_original_prefix_gate':'PASS','earned_rewards':rewards,'status':'HELD_ROOT_SEAL_REQUIRED'},indent=2))


if __name__=='__main__':main()
