"""Append-only held phase contracts for the inspection-safe fallback drain."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def read(path):return json.loads(Path(path).read_text())


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin(path):return dict(path=str(path),sha256=sha(path))


def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    os.sched_setaffinity(0,{46,47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    now=datetime.now(timezone.utc).isoformat();old_path=HERE/'grpo31-genuine-episode-resume-20261008-preparation-v4.json'
    names=('grpo31_genuine_supervisor_v5_resume_20261008.py','grpo31_genuine_readout_v4_resume_20261008.py',
        'grpo31_genuine_drain_cpu_proof_resume_20261008.py','grpo31_genuine_drain_preparation_resume_20261008.py',
        'grpo31-genuine-episode-resume-20261008-drain-cpu-proof-v1.json',
        'grpo31-genuine-episode-resume-20261008-independent-source-review-v3.json')
    blocker=HERE/names[-1]
    if sha(blocker)!='38179f8b54f7a6dfa8329895a985b34f0f69ebbab33d7486e68e07a086051fbb':raise ValueError('Retained source blocker changed')
    extra={str(HERE/name):sha(HERE/name) for name in names}
    policy=dict(routine_inspection_errors='Retry and retain first32 bounded messages plus total count until original deadline; no routine inspection exception can escape the drain.',
        per_inspection_subprocess_timeout='min(original8seconds, exact remaining original deadline)',
        explicit_terminal_fields=['ActiveState','MainPID','ControlGroup'],terminal_states=['inactive','failed'],terminal_PID='0',
        empty_reported_ControlGroup_or_successful_empty_cgroup_required=True,no_unverified_signals=True,
        controller_interruption_and_BaseException_propagate=True,
        service_deadline='min(began+3500, launch_monotonic+15+3330)',
        episode_deadline='min(began+3500, episode.launch_monotonic+15+2040+120)',
        lifetime_or_numerical_changes=False)
    prep_path=HERE/'grpo31-genuine-episode-resume-20261008-preparation-v5.json'
    actual_path=HERE/'grpo31-genuine-episode-resume-20261008-admitted-plan-v6.json'
    plan=read(old_path);plan.update(created_utc=now,worker=pin(HERE/names[0]),CPU_proof=pin(HERE/names[4]),
        inspection_safe_drain_policy=policy,retained_source_review_blocker=pin(blocker))
    plan['source_sha256'].update(extra);plan['source_sha256'][str(old_path)]=sha(old_path);write(prep_path,plan)
    manifest_path=HERE/'grpo31-genuine-episode-resume-20261008-manifest-preparation-v5.json'
    manifest=read(HERE/'grpo31-genuine-episode-resume-20261008-manifest-preparation-v4.json')
    manifest.update(label='grpo31_genuine_one_episode_resume_20261008_v6',
        command=['/usr/bin/python3',str(HERE/names[0]),'--run','--plan',str(actual_path),'--output','{output}'])
    manifest['source_sha256']=dict(plan['source_sha256'],**{str(prep_path):sha(prep_path)});write(manifest_path,manifest)
    cpu_path=HERE/'grpo31-genuine-episode-resume-20261008-readout-preparation-v4.json'
    cpu=read(HERE/'grpo31-genuine-episode-resume-20261008-readout-preparation-v3.json')
    cpu.update(created_utc=now,reader=pin(HERE/names[1]),CPU_proof=pin(HERE/names[4]),GPU_preparation=pin(prep_path),
        GPU_manifest_preparation=pin(manifest_path),
        GPU_manifest=dict(path=str(HERE/'grpo31-genuine-episode-resume-20261008-manifest-v6.json'),sha256=None),
        GPU_admitted_plan=dict(path=str(actual_path),sha256=None),
        GPU_job=str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_genuine_one_episode_resume_20261008_v6'),
        inspection_safe_drain_policy=policy,
        admission_policy=cpu['admission_policy'].replace('admitted-plan-v5','admitted-plan-v6'),
        future_binding_policy=cpu['future_binding_policy'].replace('v5','v6'))
    cpu['source_sha256'].update(plan['source_sha256']);cpu['source_sha256'].update({str(prep_path):sha(prep_path),str(manifest_path):sha(manifest_path)})
    write(cpu_path,cpu)
    files=[HERE/name for name in names]+[prep_path,manifest_path,cpu_path]
    freeze=dict(schema='grpo31_genuine_inspection_safe_source_freeze_v1',created_utc=now,status='FROZEN_DEFAULT_OFF_READY_FOR_PRIMARY_REVIEW',
        files=[pin(path) for path in files],reused_numeric_source_freeze=pin(HERE/'grpo31-genuine-episode-resume-20261008-source-freeze-v4.json'),
        GPU_actual_admitted_plan=str(actual_path),GPU_actual_manifest=str(HERE/'grpo31-genuine-episode-resume-20261008-manifest-v6.json'),
        GPU_actual_job=str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_genuine_one_episode_resume_20261008_v6'),
        CPU_actual_admitted_plan=str(HERE/'grpo31-genuine-episode-resume-20261008-readout-admitted-plan-v5.json'),
        root_additions_allowed=dict(GPU_plan=['root_source_admission'],manifest=['dispatch_allowed=True'],CPU_plan=['root_source_admission']),
        services='Reuse still-fresh never-launchedGen3/EP3 templates from held numeric packet; original PP1actor5:8077 and PP3summary2/3/4:8078.',
        GPU_calls=0,framework_imports=0,service_launches=0,scope='Only fallback inspection handling and routing changed; all numeric count/byte/reserve, geometry, source, lifetime, affinity, original episode and strict native density gates unchanged.')
    write(HERE/'grpo31-genuine-episode-resume-20261008-source-freeze-v5.json',freeze)
    print(json.dumps(dict(status=freeze['status'],GPU_preparation=pin(prep_path),manifest_preparation=pin(manifest_path),CPU_preparation=pin(cpu_path),source_closure_count=len(plan['source_sha256']))))


if __name__=='__main__':main()
