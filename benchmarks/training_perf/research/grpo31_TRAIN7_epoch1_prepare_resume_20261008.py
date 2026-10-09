"""Held original task7 epoch1 continuation; exact earned prefix required before sealing."""
import argparse
import hashlib
import json
from pathlib import Path

import grpo31_TRAIN7_service_resume_20261008 as service
import grpo31_TRAIN7_supervisor_v2_resume_20261008 as worker
import grpo31_TRAIN7_readout_v4_resume_20261008 as reader

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=worker.names(0)
PREFIX=worker.names(1)
SKELETON=HERE/(PREFIX+'-held-skeleton-v1.json')


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def link(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2,sort_keys=True);stream.write('\n')
    return link(path)


def skeleton():
    plan=json.loads((HERE/(OLD+'-preparation-v2.json')).read_text())
    actual=json.loads((HERE/(OLD+'-admitted-plan-v3.json')).read_text())
    sources={**plan['source_sha256'],**actual['source_sha256']}
    templates={}
    for name,role,identity,port in [('acting','actor','RESUMHEADPP1TRAIN7FASTAPI13786E1OCT08A',8081),
        ('summary','compactor','RESUMFROZENTRAIN7FASTAPI13786E1OCT08A',8082)]:
        value=service.build(role,identity,port,False)
        if Path(value['resource_request']['artifact_root']).exists() or service.private_tmp(identity).exists():
            raise ValueError('Fresh task7 epoch1 artifact/privateTMP required')
        templates[name]=write(HERE/(PREFIX+'-'+name+'-held-service-template-v1.json'),value)
        sources[templates[name]['path']]=templates[name]['sha256']
    for path in [Path(__file__).resolve(),Path(reader.__file__).resolve(),HERE/(OLD+'-admitted-plan-v3.json'),
       HERE/(OLD+'-manifest-v2.json'),HERE/(OLD+'-readout-v4-CPU-source-proof-v1.json')]:
        sources[str(path)]=sha(path)
    plan.update(epoch_index=1,bounded_attempt_index=1,initial_completed_attempts=1,
        pending_attempt_indices=list(range(1,6)),prior_partial_group=None,default_off=True,dispatch_admitted=False,
        service_templates=templates,episode_id='GRPO31TRAIN7FASTAPI13786E1OCT08A',
        source_sha256=dict(sorted(sources.items())),
        command=['/usr/bin/python3',str(Path(worker.__file__).resolve()),'--run','--plan',
          str(HERE/(PREFIX+'-admitted-plan-v3.json')),'--output','{output}'],
        prospective_readouts={mode:str(HERE/(PREFIX+'-readout-'+mode+'-preparation-v4.json')) for mode in ('audit','chunk','join')})
    plan.pop('CPU_proof',None)
    return write(SKELETON,dict(schema='grpo31_TRAIN7_epoch1_default_off_held_skeleton_v1',
        default_off=True,dispatch_admitted=False,plan=plan,
        missing_prerequisite='Genuine original CURRENT typed prefix1 with root source authority; no actual prefix or outcome assumed.',
        no_dispatch_before_binding=True,original_lifetimes_and_objective_unchanged=True))


def bind(prefix,authority,proof):
    plan=json.loads(SKELETON.read_text())['plan'];witness=json.loads(proof.read_text())
    if witness['status']!='PASS':raise ValueError('Bounded original-prefix source proof required')
    plan['prior_partial_group']={**link(prefix), 'source_admission':link(authority)}
    handoff=worker.prescribed_gate(plan)
    if handoff['completed_attempts_before_epoch']!=1 or handoff['pending_attempt_indices']!=list(range(1,6)):
        raise ValueError('Only exact earned prefix1 permits this held epoch1')
    for item in [link(prefix),link(authority),link(proof),witness['proof_source']]:
        plan['source_sha256'][item['path']]=item['sha256']
    plan.update(CPU_proof=link(proof),source_sha256=dict(sorted(plan['source_sha256'].items())))
    preparation=write(HERE/(PREFIX+'-preparation-v2.json'),plan)
    manifest=json.loads((HERE/(OLD+'-manifest-preparation-v2.json')).read_text())
    manifest.update(label='grpo31_TRAIN7_fastapi13786_epoch1_resume_20261008_v2',command=plan['command'],
        source_sha256={**plan['source_sha256'],preparation['path']:preparation['sha256']},default_off=True,dispatch_admitted=False)
    mf=write(HERE/(PREFIX+'-manifest-preparation-v2.json'),manifest);cpus={}
    for mode in ('audit','chunk','join'):
        cpu=json.loads((HERE/(OLD+'-readout-'+mode+'-preparation-v4.json')).read_text())
        cpu.update(epoch_index=1,CPU_proof=link(proof),
          GPU_exact_manifest_path=str(HERE/(PREFIX+'-manifest-v2.json')),
          GPU_exact_admitted_plan_path=str(HERE/(PREFIX+'-admitted-plan-v3.json')),
          source_sha256={**plan['source_sha256'],preparation['path']:preparation['sha256'],mf['path']:mf['sha256']},
          command=['/usr/bin/python3',str(Path(reader.__file__).resolve()),'--run','--mode',mode,'--epoch','1',
            '--plan','{root_earned_exact_admitted_plan}','--output','{root_append_only_actual_output}'])
        cpus[mode]=write(HERE/(PREFIX+'-readout-'+mode+'-preparation-v4.json'),cpu)
    return dict(GPU_preparation=preparation,manifest_preparation=mf,CPU_preparations=cpus)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--skeleton',action='store_true')
    parser.add_argument('--bind',action='store_true');parser.add_argument('--prefix',type=Path)
    parser.add_argument('--authority',type=Path);parser.add_argument('--proof',type=Path);args=parser.parse_args()
    if args.skeleton:print(json.dumps(skeleton()));return
    if args.bind:
        if not all([args.prefix,args.authority,args.proof]):raise ValueError('All actual earned bindings required')
        print(json.dumps(bind(args.prefix.resolve(),args.authority.resolve(),args.proof.resolve())));return
    print('DEFAULT_OFF')


if __name__=='__main__':main()
