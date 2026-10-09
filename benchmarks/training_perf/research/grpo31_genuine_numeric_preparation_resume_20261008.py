"""Create-only prospective fresh episode packet; no services, model, or GPU calls."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def read(path):return json.loads(Path(path).read_text())


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin(path):return dict(path=str(path),sha256=sha(path))


def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    os.sched_setaffinity(0,{46,47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));sys.path.insert(0,str(HERE))
    old=read(HERE/'grpo31-genuine-episode-resume-20261008-preparation-v3.json')
    now=datetime.now(timezone.utc).isoformat()
    names=('grpo31_genuine_numeric_resume_20261008.py','grpo31_genuine_authority_v2_resume_20261008.py',
        'grpo31_genuine_service_v2_resume_20261008.py','grpo31_genuine_site_v2_resume_20261008/sitecustomize.py',
        'grpo31_genuine_capture_v2_resume_20261008.py','grpo31_genuine_episode_entry_v3_resume_20261008.py',
        'grpo31_genuine_supervisor_v4_resume_20261008.py','grpo31_genuine_readout_v3_resume_20261008.py',
        'grpo31_genuine_numeric_cpu_proof_resume_20261008.py','grpo31_genuine_numeric_preparation_resume_20261008.py',
        'grpo31-genuine-episode-resume-20261008-numeric-cpu-proof-v1.json',
        'grpo31-genuine-episode-resume-20261008-failure-analysis-v2.json')
    extra={str(HERE/name):sha(HERE/name) for name in names}
    budget=dict(record_limit=131072,file_byte_limit=160*2**20,every_observation_recorded=True,
        one_visible_device_required=True,reserve_bytes=2*2**30,scope='Actor GPUModelRunner observations, through owned episode/service closure',
        healthy_request_engineering_allowance=dict(max_steps=60,max_output_tokens=2048,max_prefill_chunks=32,
            startup_capacity_allowance=256,computed_rows=60*(2048+32)+256,slack_rows=131072-(60*(2048+32)+256)),
        derivation_limit='Original source has context32768,chunk1024,maxoutput2048,maxsteps60 and max_num_seqs1.131072 is an engineering bound for the healthy path; no maximum-retry/internal-runner-call theorem is claimed. The count/byte cap remains an explicit failure, never silent row dropping.',
        native_math_or_density_threshold_changes=False)
    packet_path=HERE/'grpo31-genuine-episode-resume-20261008-source-packet-v2.json'
    packet=read(HERE/'grpo31-genuine-episode-resume-20261008-source-packet-v1.json')
    packet.update(created_utc=now,numeric_episode_observation_budget=budget,
        retained_observer_failure=pin(HERE/'grpo31-genuine-episode-resume-20261008-failure-analysis-v2.json'))
    packet['source_sha256'].update({str(Path(name).relative_to(ROOT)):digest for name,digest in extra.items()})
    packet['source_sha256'][str((HERE/'grpo31-genuine-episode-resume-20261008-source-packet-v1.json').relative_to(ROOT))]=sha(HERE/'grpo31-genuine-episode-resume-20261008-source-packet-v1.json')
    write(packet_path,packet)
    import grpo31_genuine_service_v2_resume_20261008 as service
    templates={}
    for name,role,identity,port in [('acting','actor','RESUMHEADPP1OCT08GEN3',8077),('summary','compactor','RESUMFROZENOCT08GEN3',8078)]:
        path=HERE/f'grpo31-genuine-episode-resume-20261008-{name}-service-template-v3.json'
        template=service.build(role,identity,port,False);write(path,template);templates[name]=pin(path)
    plan_path=HERE/'grpo31-genuine-episode-resume-20261008-preparation-v4.json'
    admitted_path=HERE/'grpo31-genuine-episode-resume-20261008-admitted-plan-v5.json'
    plan=dict(old,created_utc=now,worker=pin(HERE/'grpo31_genuine_supervisor_v4_resume_20261008.py'),
        CPU_proof=pin(HERE/'grpo31-genuine-episode-resume-20261008-numeric-cpu-proof-v1.json'),source_packet=pin(packet_path),
        service_templates=templates,episode_id='GRPO31GENUINEOCT08EP3',numeric_episode_observation_budget=budget,
        retained_observer_failed_phase=pin(HERE/'grpo31-genuine-episode-resume-20261008-failure-analysis-v2.json'))
    plan['source_sha256']=dict(old['source_sha256'],**extra)
    for path in [packet_path,HERE/'grpo31-genuine-episode-resume-20261008-preparation-v3.json',*(Path(t['path']) for t in templates.values())]:
        plan['source_sha256'][str(path)]=sha(path)
    write(plan_path,plan)
    manifest_path=HERE/'grpo31-genuine-episode-resume-20261008-manifest-preparation-v4.json'
    manifest=read(HERE/'grpo31-genuine-episode-resume-20261008-manifest-preparation-v3.json')
    manifest.update(label='grpo31_genuine_one_episode_resume_20261008_v5',
        command=['/usr/bin/python3',str(HERE/'grpo31_genuine_supervisor_v4_resume_20261008.py'),'--run','--plan',str(admitted_path),'--output','{output}'])
    manifest['source_sha256']=dict(plan['source_sha256'],**{str(plan_path):sha(plan_path)});write(manifest_path,manifest)
    cpu=read(HERE/'grpo31-genuine-episode-resume-20261008-readout-preparation-v2.json')
    cpu.update(created_utc=now,reader=pin(HERE/'grpo31_genuine_readout_v3_resume_20261008.py'),
        CPU_proof=pin(HERE/'grpo31-genuine-episode-resume-20261008-numeric-cpu-proof-v1.json'),
        GPU_preparation=pin(plan_path),GPU_manifest_preparation=pin(manifest_path),
        GPU_manifest=dict(path=str(HERE/'grpo31-genuine-episode-resume-20261008-manifest-v5.json'),sha256=None),
        GPU_admitted_plan=dict(path=str(admitted_path),sha256=None),
        GPU_job=str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_genuine_one_episode_resume_20261008_v5'),
        numeric_episode_observation_budget=budget,
        admission_policy=cpu['admission_policy'].replace('admitted-plan-v4','admitted-plan-v5')+' Every actor memory row is streamed after closure: full same-epoch capacity prefix, contiguous sequence, PID/invocation/UUID/device and2GiB reserve;131072row/160MiB bounds. No numerical threshold changes.',
        future_binding_policy=cpu['future_binding_policy'].replace('v4','v5'))
    cpu['source_sha256']=dict(cpu['source_sha256'],**plan['source_sha256'])
    cpu['source_sha256'].update({str(plan_path):sha(plan_path),str(manifest_path):sha(manifest_path)})
    cpu_path=HERE/'grpo31-genuine-episode-resume-20261008-readout-preparation-v3.json';write(cpu_path,cpu)
    files=[HERE/name for name in names]+[packet_path,plan_path,manifest_path,cpu_path,*[Path(t['path']) for t in templates.values()]]
    freeze=dict(schema='grpo31_genuine_numeric_source_freeze_v1',created_utc=now,status='FROZEN_DEFAULT_OFF_READY_FOR_PRIMARY_REVIEW',
        GPU_calls=0,service_launches=0,framework_imports=0,model_payload_reads=0,
        files=[pin(path) for path in files],GPU_actual_admitted_plan=str(admitted_path),
        CPU_actual_admitted_plan=str(HERE/'grpo31-genuine-episode-resume-20261008-readout-admitted-plan-v4.json'),
        root_additions_allowed=dict(GPU_plan=['root_source_admission'],manifest=['dispatch_allowed=True'],CPU_plan=['root_source_admission']),
        scope='Fresh namespaces and observer count/byte budget only. Prior failed episodes/results remain immutable. Original service/episode/source/sampler/density/objective/lease/affinity/lifetime/resource gates remain.')
    write(HERE/'grpo31-genuine-episode-resume-20261008-source-freeze-v4.json',freeze)
    print(json.dumps(dict(status=freeze['status'],GPU_preparation=pin(plan_path),manifest_preparation=pin(manifest_path),
        CPU_preparation=pin(cpu_path),source_packet=pin(packet_path),source_closure_count=len(plan['source_sha256']))))


if __name__=='__main__':main()
