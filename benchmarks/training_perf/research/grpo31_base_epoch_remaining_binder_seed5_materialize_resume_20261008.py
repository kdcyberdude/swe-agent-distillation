"""Default-off late materialization of seed5 from an actually earned prefix5."""
import argparse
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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--materialize',action='store_true')
    parser.add_argument('--prior-sha256');parser.add_argument('--root-admission-sha256')
    args=parser.parse_args()
    if not args.materialize:
        if args.prior_sha256 or args.root_admission_sha256:raise ValueError('Explicit materialization required')
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0,"future_outcome_reads":0}');return
    for value in (args.prior_sha256,args.root_admission_sha256):
        if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Both concrete actual root-earned prefix5 SHA256 pins required')
    prefix='grpo31-base-epoch-group-seed5-resume-20261008'
    old_paths=[HERE/(prefix+'-'+suffix+'.json') for suffix in
        ('preparation-skeleton-v3','manifest-preparation-skeleton-v3','readout-preparation-skeleton-v3')]
    gpu,mf,cpu=[json.loads(path.read_text()) for path in old_paths]
    group_path=HERE/'grpo31-base-remaining-prefix5-resume-20261008-result-v2.json'
    authority_path=HERE/'grpo31-base-remaining-prefix5-resume-20261008-root-source-admission-v2.json'
    prior=descriptor(group_path);prior['source_admission']=descriptor(authority_path)
    if prior['sha256']!=args.prior_sha256 or prior['source_admission']['sha256']!=args.root_admission_sha256:
        raise ValueError('Exact actual earned prefix5 and source authority required')
    group=json.loads(group_path.read_text());rewards=[row['reward'] for row in group['episodes']]
    if group['completed_attempts']!=5 or group['pending_attempts']!=1 or group['records'] is not None:
        raise ValueError('Original actual completed5 partial prefix required')
    source={**gpu['source_sha256'],**{str(path.resolve()):descriptor(path)['sha256'] for path in
        (*old_paths,group_path,authority_path,Path(__file__))}}
    policy=('Materialized from frozen skeleton-v3 only after exact root-earned prefix5 and unchanged real rewards. '
        'Original seed5/2026092905, task/objective/math/lifetimes/resources and distinct owner epochs retained. '
        'Root alone admits GPU actual-v5/job-v5 and CPU actual-v7; actual manifest preserves held True/False flags and adds only dispatch_allowed=True.')
    gpu.update(prior_partial_group=prior,original_completed_rewards_not_repaired=rewards,completed_attempts_reused=5,
        pending_prerequisite_before_dispatch='NONE_ACTUAL_ROOT_ADMITTED_COMPLETED5_PREFIX',source_sha256=source,
        held_skeleton_materialization_policy=policy,frozen_skeleton_predecessor=descriptor(old_paths[0]))
    supervisor.prepared(5)['partial_gate'](gpu)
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
