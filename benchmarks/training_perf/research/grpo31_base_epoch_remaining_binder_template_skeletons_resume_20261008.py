"""Held seeds4/5: exact generated service templates, no future outcomes."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent


def descriptor(path):
    path=Path(path).resolve()
    return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def save(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
    return descriptor(path)


def main():
    worker=HERE/'grpo31_base_epoch_next_supervisor_v4_resume_20261008.py'
    reader=HERE/'grpo31_base_epoch_next_readout_v6_resume_20261008.py'
    proof=HERE/'grpo31-base-remaining-exact-service-templates-resume-20261008-CPU-proof-v1.json'
    proof_source=HERE/'grpo31_base_epoch_remaining_binder_template_CPU_proof_resume_20261008.py'
    outputs=[]
    for index in (4,5):
        prefix=f'grpo31-base-epoch-group-seed{index}-resume-20261008'
        old_paths=[HERE/(prefix+'-'+suffix+'.json') for suffix in
            ('preparation-skeleton-v2','manifest-preparation-skeleton-v2','readout-preparation-skeleton-v2')]
        gpu,mf,cpu=[json.loads(path.read_text()) for path in old_paths]
        if gpu['prior_partial_group'] is not None or gpu['original_completed_rewards_not_repaired'] is not None:
            raise ValueError('Only held future skeletons without outcomes may be advanced')
        templates={role:descriptor(HERE/(prefix+'-'+role+'-service-template-held-v2.json')) for role in ('acting','summary')}
        additions=[worker,reader,proof,proof_source,Path(__file__),*old_paths,*(Path(x['path']) for x in templates.values())]
        source={**gpu['source_sha256'],**{str(path.resolve()):descriptor(path)['sha256'] for path in additions}}
        policy=(f'Held only: require actual root-admitted completed{index} prefix and its exact earned exports/rewards before materialization. '
            'No future outcome read or fabricated reward. Fresh held original build templates-v2 use exact identity-derived TMP. '
            'Materialize GPU preparation-v4/manifest-preparation-v4/CPU preparation-v6; root admits GPU actual-plan-v5/job-v5 and CPU actual-plan-v7. '
            'Actual manifest retains default_off=True/dispatch_admitted=False and adds only dispatch_allowed=True. Original objective/math/limits unchanged.')
        gpu.update(worker=descriptor(worker),CPU_proof=descriptor(proof),CPU_proof_source=descriptor(proof_source),
            service_templates=templates,source_sha256=source,prospective_readout_path=str(HERE/(prefix+'-readout-preparation-v6.json')),
            supersedes_exact_template_metadata_only=descriptor(old_paths[0]),held_skeleton_materialization_policy=policy)
        gpu_desc=save(HERE/(prefix+'-preparation-skeleton-v3.json'),gpu)
        mf.update(label=f'grpo31_BASE_epoch_seed{index}_resume_20261008_v5',source_sha256=source,
            supersedes_exact_template_metadata_only=descriptor(old_paths[1]),held_skeleton_materialization_policy=policy)
        mf['command'][1]=str(worker)
        mf['command'][mf['command'].index('--plan')+1]=str(HERE/(prefix+'-admitted-plan-v5.json'))
        mf_desc=save(HERE/(prefix+'-manifest-preparation-skeleton-v3.json'),mf)
        cpu.update(reader=descriptor(reader),CPU_proof=descriptor(proof),CPU_proof_source=descriptor(proof_source),
            exact_GPU_manifest_path=str(HERE/(prefix+'-manifest-v5.json')),
            exact_GPU_admitted_plan_path=str(HERE/(prefix+'-admitted-plan-v5.json')),
            GPU_job=str(ROOT/f'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_BASE_epoch_seed{index}_resume_20261008_v5'),
            source_sha256={**cpu['source_sha256'],**source,gpu_desc['path']:gpu_desc['sha256'],mf_desc['path']:mf_desc['sha256']},
            original_GPU_preparation_unchanged=gpu_desc,supersedes_exact_template_metadata_only=descriptor(old_paths[2]),
            held_skeleton_materialization_policy=policy)
        cpu['command'][1]=str(reader)
        cpu['command'][cpu['command'].index('--plan')+1]=str(HERE/(prefix+'-readout-admitted-plan-v7.json'))
        cpu['command'][cpu['command'].index('--output')+1]=str(HERE/(prefix+'-case-CURRENT-result-v3.json'))
        cpu_desc=save(HERE/(prefix+'-readout-preparation-skeleton-v3.json'),cpu)
        outputs.append({'index':index,'GPU_skeleton':gpu_desc,'manifest_skeleton':mf_desc,'CPU_skeleton':cpu_desc})
    print(json.dumps({'status':'HELD_UNBOUND_NO_DISPATCH','outputs':outputs},indent=2))


if __name__=='__main__':main()
