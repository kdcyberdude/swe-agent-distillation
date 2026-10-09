"""Append-only preparation: controller4GiB cap, exact same service/objective math."""
from datetime import datetime,timezone
import json
from pathlib import Path

import grpo31_genuine_authority_resume_20261008 as d

HERE=Path(__file__).resolve().parent


def spec(path):return dict(path=str(Path(path).resolve()),sha256=d.sha(path))


def main():
    oldprep=HERE/'grpo31-genuine-episode-resume-20261008-preparation-v1.json'
    prep=d.read(oldprep);oldmanifest=d.read(HERE/'grpo31-genuine-episode-resume-20261008-manifest-preparation-v1.json')
    prep['created_utc']=datetime.now(timezone.utc).isoformat()
    prep['worker']=spec(HERE/'grpo31_genuine_supervisor_v2_resume_20261008.py')
    prep['CPU_proof']=spec(HERE/'grpo31-genuine-episode-resume-20261008-cpu-proof-v3.json')
    prep['resources']['controller_address_space_GiB']=4
    prep['controller_cap_correction']='V1 source/packet never dispatched. Explicit RLIMIT_AS4GiB caps the controller separately from128GiB systemd services+4GiB episode+8GiB Docker. No objective, model, sampler, native density, service lifetime or total144GiB/21CPU cap changed.'
    for path in (oldprep,HERE/'grpo31-genuine-episode-resume-20261008-source-freeze-v1.json',
        HERE/'grpo31-genuine-episode-resume-20261008-cpu-proof-v2.json',HERE/'grpo31-genuine-episode-resume-20261008-cpu-proof-v3.json',
        HERE/'grpo31_genuine_supervisor_v2_resume_20261008.py',HERE/'grpo31_genuine_cpu_proof_v3_resume_20261008.py',Path(__file__)):
        prep['source_sha256'][str(path)]=d.sha(path)
    newprep=HERE/'grpo31-genuine-episode-resume-20261008-preparation-v2.json';d.write(newprep,prep)
    oldmanifest.update(label='grpo31_genuine_one_episode_resume_20261008_v3',
        command=['/usr/bin/python3',str(HERE/'grpo31_genuine_supervisor_v2_resume_20261008.py'),'--run','--plan',
            str(HERE/'grpo31-genuine-episode-resume-20261008-admitted-plan-v3.json'),'--output','{output}'],
        source_sha256={**prep['source_sha256'],str(newprep):d.sha(newprep)})
    path=HERE/'grpo31-genuine-episode-resume-20261008-manifest-preparation-v2.json';d.write(path,oldmanifest)
    d.write(HERE/'grpo31-genuine-episode-resume-20261008-source-freeze-v2.json',dict(status='DEFAULT_OFF_SOURCE_PACKET_PREPARED_FOR_ROOT_REVIEW',
        preparation=spec(newprep),manifest=spec(path),worker=prep['worker'],CPU_proof=prep['CPU_proof'],
        source_pins=len(prep['source_sha256']),GPU_calls=0,framework_imports=0,service_launches=0,Docker_calls=0,episode_attempts=0,
        retained_v1_never_dispatched=True,protected_new_fields=['resources.controller_address_space_GiB','controller_cap_correction'],
        actual_admission_extra_fields_allowed=['root_source_admission'],actual_admission_filename='grpo31-genuine-episode-resume-20261008-admitted-plan-v3.json',
        scope='Only four exact source seams: preparation path, admitted plan path,4GiB controller hard cap, scalar resource witness. Original service/episode/objective/native gates and3500/3600 limits unchanged.'))
    print(json.dumps(dict(preparation=spec(newprep),manifest=spec(path),source_pins=len(prep['source_sha256']))))


if __name__=='__main__':main()
