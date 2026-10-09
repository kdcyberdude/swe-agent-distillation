"""Append-only seed3 held packet with real identity-derived service templates."""
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent


def descriptor(path):
    path=Path(path).resolve()
    return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def save(path,value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
    return descriptor(path)


def main():
    prefix='grpo31-base-epoch-group-seed3-resume-20261008'
    proof=HERE/'grpo31-base-remaining-exact-service-templates-resume-20261008-CPU-proof-v1.json'
    with proof.open('xb') as stream:stream.write(Path('/tmp/grpo31-template-CPU-proof-v1.json').read_bytes())
    worker=HERE/'grpo31_base_epoch_next_supervisor_v4_resume_20261008.py'
    reader=HERE/'grpo31_base_epoch_next_readout_v6_resume_20261008.py'
    proof_source=HERE/'grpo31_base_epoch_remaining_binder_template_CPU_proof_resume_20261008.py'
    old_paths=[HERE/(prefix+'-'+suffix+'.json') for suffix in
        ('preparation-v3','manifest-preparation-v3','readout-preparation-v5')]
    gpu,mf,cpu=[json.loads(path.read_text()) for path in old_paths]
    failed=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_BASE_epoch_seed3_resume_20261008_v4/receipt.json'
    new_templates={role:descriptor(HERE/(prefix+'-'+role+'-service-template-held-v2.json')) for role in ('acting','summary')}
    additions=[worker,reader,proof_source,proof,Path(__file__),failed,*old_paths,
        *(Path(item['path']) for item in new_templates.values())]
    source={**gpu['source_sha256'],**{str(path.resolve()):descriptor(path)['sha256'] for path in additions}}
    scope=('Correct only copied opaque private_TMP hashes using unchanged original service.build for the exact per-attempt identities; '
        'all template fields except private_TMP, original execute/math/lifetimes/resources/owners/episode bodies unchanged. '
        'Append worker-v4/job-v5/GPU-preparation-v4/admitted-v5/manifest-preparation-v4 and reader-v6/CPU-preparation-v6/admitted-v7 routes. '
        'Real positive execute passes both complete service template gates, and old copied templates reproduce the failure before launch.')
    retained=dict(**descriptor(failed),original_episode_started=False,services_launched=False,optimizer_steps=0)
    gpu.update(worker=descriptor(worker),CPU_proof=descriptor(proof),CPU_proof_source=descriptor(proof_source),
        service_templates=new_templates,source_sha256=source,
        prospective_readout_path=str(HERE/(prefix+'-readout-preparation-v6.json')),
        supersedes_exact_template_metadata_only=descriptor(old_paths[0]),retained_failed_template_phase=retained,
        exact_template_metadata_repair=scope,
        held_skeleton_materialization_policy=('Original seed3, actual root-admitted completed3 prefix and genuine rewards1,1,1 retained. '
            'Root alone admits GPU actual-v5/job-v5. Actual manifest preserves default_off=True/dispatch_admitted=False and adds only dispatch_allowed=True.'))
    gpu_path=HERE/(prefix+'-preparation-v4.json')
    gpu_desc=save(gpu_path,gpu)
    mf.update(label='grpo31_BASE_epoch_seed3_resume_20261008_v5',
        source_sha256={**source,gpu_desc['path']:gpu_desc['sha256']},
        supersedes_exact_template_metadata_only=descriptor(old_paths[1]),exact_template_metadata_repair=scope,
        held_skeleton_materialization_policy=('Concrete completed3 prefix fixed in preparation-v4. GPU actual-plan-v5/job-v5; '
            'manifest remains held default_off=True/dispatch_admitted=False, root adds only dispatch_allowed=True.'))
    mf['command'][1]=str(worker)
    mf['command'][mf['command'].index('--plan')+1]=str(HERE/(prefix+'-admitted-plan-v5.json'))
    mf_desc=save(HERE/(prefix+'-manifest-preparation-v4.json'),mf)
    cpu.update(reader=descriptor(reader),CPU_proof=descriptor(proof),CPU_proof_source=descriptor(proof_source),
        exact_GPU_manifest_path=str(HERE/(prefix+'-manifest-v5.json')),
        exact_GPU_admitted_plan_path=str(HERE/(prefix+'-admitted-plan-v5.json')),
        GPU_job=str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_BASE_epoch_seed3_resume_20261008_v5'),
        source_sha256={**cpu['source_sha256'],**source,gpu_desc['path']:gpu_desc['sha256'],mf_desc['path']:mf_desc['sha256']},
        original_GPU_preparation_unchanged=gpu_desc,supersedes_exact_template_metadata_only=descriptor(old_paths[2]),
        retained_failed_template_phase=retained,change_scope=scope,
        decision=('Prospectively verify and export original seed3 cases/CURRENT once after exact source-admitted GPU-v5 archive; '
            'original density/source/arithmetic gates and concrete prefix3 retained. No GPU/HTTP/rollout/optimizer in CPU reader.'),
        held_skeleton_materialization_policy=('Original seed3_v5 bound to completed3 prefix; GPU manifest/plan descriptors remain None only here '
            'until root fills exact actual manifest-v5/admitted-plan-v5 in CPU actual-plan-v7.'))
    cpu['command'][1]=str(reader)
    cpu['command'][cpu['command'].index('--plan')+1]=str(HERE/(prefix+'-readout-admitted-plan-v7.json'))
    cpu['command'][cpu['command'].index('--output')+1]=str(HERE/(prefix+'-case-CURRENT-result-v3.json'))
    cpu_desc=save(HERE/(prefix+'-readout-preparation-v6.json'),cpu)
    print(json.dumps({'GPU_preparation':gpu_desc,'manifest_preparation':mf_desc,'CPU_preparation':cpu_desc,
        'worker':descriptor(worker),'reader':descriptor(reader),'CPU_proof':descriptor(proof),
        'templates':new_templates,'status':'HELD_NOT_DISPATCHED'},indent=2))


if __name__=='__main__':main()
