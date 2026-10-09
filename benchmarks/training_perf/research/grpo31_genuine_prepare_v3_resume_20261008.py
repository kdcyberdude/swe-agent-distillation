"""Fresh single-attempt exec-affinity correction; no model/objective change."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import grpo31_genuine_authority_resume_20261008 as d
import grpo31_genuine_service_resume_20261008 as service


def spec(path):return dict(path=str(path),sha256=d.sha(path))


def main():
    prep=d.read(HERE/'grpo31-genuine-episode-resume-20261008-preparation-v2.json')
    manifest=d.read(HERE/'grpo31-genuine-episode-resume-20261008-manifest-preparation-v2.json')
    prep.update(created_utc=datetime.now(timezone.utc).isoformat(),worker=spec(HERE/'grpo31_genuine_supervisor_v3_resume_20261008.py'),
        CPU_proof=spec(HERE/'grpo31-genuine-episode-resume-20261008-affinity-cpu-proof-v1.json'),episode_id='GRPO31GENUINEOCT08EP2',
        CPU_affinity_correction='V3 old phase failed before original run_attempt. User cgroup lacks cpuset; AllowedCPUs is not actual affinity proof. Explicit taskset is shared by BOTH model services and episode without changing final exec argv/env. Actual8-core resident witness/gate plus preguard2-core/thread-env scalar witness required; source/objective/native thresholds/lifetimes/resources unchanged.',
        retained_failed_phase=spec(HERE/'grpo31-genuine-episode-resume-20261008-failure-analysis-v1.json'))
    prep['service_templates']={}
    for name,role,ident,port in [('acting','actor','RESUMHEADPP1OCT08GEN2',8075),('summary','compactor','RESUMFROZENOCT08GEN2',8076)]:
        path=HERE/f'grpo31-genuine-episode-resume-20261008-{name}-service-template-v2.json';d.write(path,service.build(role,ident,port,False))
        prep['service_templates'][name]=spec(path)
    names=['grpo31_genuine_supervisor_v3_resume_20261008.py','grpo31_genuine_episode_entry_v2_resume_20261008.py',
        'grpo31_genuine_affinity_cpu_proof_resume_20261008.py','grpo31-genuine-episode-resume-20261008-affinity-cpu-proof-v1.json',
        'grpo31-genuine-episode-resume-20261008-preparation-v2.json','grpo31-genuine-episode-resume-20261008-source-freeze-v2.json',
        'grpo31-genuine-episode-resume-20261008-failure-analysis-v1.json','grpo31-genuine-episode-resume-20261008-failure-journal-v1.txt',
        'grpo31-genuine-episode-resume-20261008-independent-source-review-v1.json',Path(__file__).name]
    names += [Path(s['path']).name for s in prep['service_templates'].values()]
    for name in names:prep['source_sha256'][str(HERE/name)]=d.sha(HERE/name)
    path=HERE/'grpo31-genuine-episode-resume-20261008-preparation-v3.json';d.write(path,prep)
    manifest.update(label='grpo31_genuine_one_episode_resume_20261008_v4',
        command=['/usr/bin/python3',prep['worker']['path'],'--run','--plan',str(HERE/'grpo31-genuine-episode-resume-20261008-admitted-plan-v4.json'),'--output','{output}'],
        source_sha256={**prep['source_sha256'],str(path):d.sha(path)})
    target=HERE/'grpo31-genuine-episode-resume-20261008-manifest-preparation-v3.json';d.write(target,manifest)
    freeze=dict(schema='grpo31_genuine_source_freeze_v3',status='DEFAULT_OFF_FRESH_EXEC_AFFINITY_PACKET_PREPARED',
        preparation=spec(path),manifest=spec(target),worker=prep['worker'],CPU_proof=prep['CPU_proof'],source_pins=len(prep['source_sha256']),
        GPU_calls=0,service_launches=0,Docker_calls=0,framework_imports=0,episode_attempts=0,
        exact_actual_admitted_plan_filename='grpo31-genuine-episode-resume-20261008-admitted-plan-v4.json',
        actual_root_GPU_plan_added_fields=['root_source_admission'],actual_root_manifest_added_fields=['dispatch_allowed'],
        new_protected_fields=['CPU_affinity_correction','retained_failed_phase'],
        changed_existing_fields=['worker','CPU_proof','service_templates','episode_id','created_utc','source_sha256'])
    d.write(HERE/'grpo31-genuine-episode-resume-20261008-source-freeze-v3.json',freeze)
    print(json.dumps(freeze))


if __name__=='__main__':main()
