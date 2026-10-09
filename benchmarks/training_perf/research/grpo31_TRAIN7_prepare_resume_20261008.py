"""Held original next canonical TRAIN collection and strict CPU readout routes."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import grpo31_TRAIN7_routes_resume_20261008 as routes
import grpo31_TRAIN7_service_resume_20261008 as service
import grpo31_TRAIN7_supervisor_v2_resume_20261008 as worker
import grpo31_TRAIN7_readout_v3_resume_20261008 as reader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = 'grpo31-base-remaining-independent-TRAIN-epoch0-resume-20261008'
PREFIX = worker.names(0)
PACKET = service.d.PLAN


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def link(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
    return link(path)


def source_packet():
    old = HERE / 'grpo31-base-remaining-independent-TRAIN-resume-20261008-source-packet-v2.json'
    packet = json.loads(old.read_text()); sources = dict(packet['source_sha256'])
    for relative, digest in sources.items():
        if sha(ROOT / relative) != digest:
            raise ValueError('Frozen native source changed: ' + relative)
    own = [Path(routes.__file__), Path(__file__), worker.PRESPEC,
           HERE / 'grpo31_TRAIN7_prespec_resume_20261008.py', old,
           HERE / 'grpo31_TRAIN7_site_resume_20261008/sitecustomize.py']
    own += [HERE / name for name in routes.NAMES.values()]
    own += [HERE / name for name in routes.SOURCES]
    sources.update({str(path.relative_to(ROOT)): sha(path) for path in own})
    packet.update(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        independently_prescribed_TRAIN_group=link(worker.PRESPEC),
        source_sha256=dict(sorted(sources.items())), original_task6_source_packet=link(old),
        scope='Independent original TRAIN#7 fastapi_13786; canonical next TRAIN index after6, frozen initial BASE/six seeds/original objective. One actual3300s PP1+PP3 epoch serves only next complete attempts passing original2340s margins; unstarted seeds retain no reward. Original native learner/whole-policy gradient and quality remain unqualified.',
        actual_TRAIN_outcomes_read=False, task_number=7, instance_id='fastapi_13786',
        prior_rewards_or_optimizer_or_exports_reused=False)
    return write(PACKET, packet)


def templates():
    result = {}
    for name, role, identity, port in (
            ('acting', 'actor', 'RESUMHEADPP1TRAIN7FASTAPI13786E0OCT08A', 8081),
            ('summary', 'compactor', 'RESUMFROZENTRAIN7FASTAPI13786E0OCT08A', 8082)):
        manifest = service.build(role, identity, port, False)
        if Path(manifest['resource_request']['artifact_root']).exists() or service.private_tmp(identity).exists():
            raise ValueError('Fresh task7 service artifact/privateTMP required')
        result[name] = write(HERE / (PREFIX + '-' + name + '-held-service-template-v1.json'), manifest)
    return result


def base():
    plan = json.loads((HERE / (OLD + '-preparation-v2.json')).read_text())
    packet = json.loads(PACKET.read_text())
    sources = dict(plan['source_sha256'])
    sources.update({str(ROOT / path): digest for path, digest in packet['source_sha256'].items()})
    sources[str(PACKET)] = sha(PACKET)
    service_templates = {name: link(HERE / (PREFIX + '-' + name + '-held-service-template-v1.json'))
                         for name in ('acting', 'summary')}
    sources.update({item['path']: item['sha256'] for item in service_templates.values()})
    for field in ('CPU_proof', 'held_metadata_predecessor', 'pending_prerequisite_before_dispatch'):
        plan.pop(field, None)
    plan.update(task={'task_number': 7, 'instance_id': 'fastapi_13786', 'partition': 'train'},
        independently_prescribed_TRAIN_group=link(worker.PRESPEC), service_templates=service_templates,
        episode_id='GRPO31TRAIN7FASTAPI13786E0OCT08A', worker=link(worker.__file__), source_packet=link(PACKET),
        source_sha256=dict(sorted(sources.items())),
        source_prespecified_trigger='Root confirms original task6 group complete; canonical next TRAIN selection uses only original index/TRAIN partition/dataset.',
        actual_TRAIN_outcomes_read=False, completed_attempts_reused=0,
        prospective_readouts={mode: str(HERE / (PREFIX + '-readout-' + mode + '-preparation-v3.json'))
                              for mode in ('audit', 'chunk', 'join')},
        exact_source_seams={'worker': 'Original persistent execute/queue/capacity/limits unchanged; task7/prespec/service/episode source identity routes only.',
                            'episode': 'Original6 seeds/run_attempt/sampler/grader/objective plus task7-only exact inverse cleanup name guard.',
                            'reader': 'Original strict audit/eight-call CURRENT chunks/complete joins unchanged; task7 source/job/path and original assembly routes only.'},
        command=['/usr/bin/python3', str(Path(worker.__file__).resolve()), '--run', '--plan',
                 str(HERE / (PREFIX + '-admitted-plan-v3.json')), '--output', '{output}'])
    return plan


def seal(proof):
    witness = json.loads(Path(proof).read_text())
    if witness['status'] != 'PASS':
        raise ValueError('Actual bounded source proof must pass')
    plan = base(); source = dict(plan['source_sha256'])
    for item in (link(proof), witness['proof_source']):
        source[item['path']] = item['sha256']
    plan.update(CPU_proof=link(proof), source_sha256=dict(sorted(source.items())))
    preparation = write(HERE / (PREFIX + '-preparation-v2.json'), plan)
    manifest = json.loads((HERE / (OLD + '-manifest-preparation-v2.json')).read_text())
    manifest.update(label='grpo31_TRAIN7_fastapi13786_epoch0_resume_20261008_v2', command=plan['command'],
                    source_sha256={**plan['source_sha256'], preparation['path']: preparation['sha256']})
    mf = write(HERE / (PREFIX + '-manifest-preparation-v2.json'), manifest)
    cpus = {}
    for mode in ('audit', 'chunk', 'join'):
        cpu = json.loads((HERE / (OLD + '-readout-' + mode + '-preparation-v3.json')).read_text())
        cpu.pop('held_predecessor', None)
        cpu.update(reader=link(reader.__file__), CPU_proof=link(proof),
                   GPU_exact_manifest_path=str(HERE / (PREFIX + '-manifest-v2.json')),
                   GPU_exact_admitted_plan_path=str(HERE / (PREFIX + '-admitted-plan-v3.json')),
                   source_sha256={**plan['source_sha256'], preparation['path']: preparation['sha256'], mf['path']: mf['sha256']},
                   command=['/usr/bin/python3', str(Path(reader.__file__).resolve()), '--run', '--mode', mode,
                            '--epoch', '0', '--plan', '{root_earned_exact_admitted_plan}', '--output', '{root_append_only_actual_output}'])
        cpus[mode] = write(HERE / (PREFIX + '-readout-' + mode + '-preparation-v3.json'), cpu)
    return {'GPU_preparation': preparation, 'manifest_preparation': mf, 'CPU_preparations': cpus}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--source-only', action='store_true')
    parser.add_argument('--seal-held', action='store_true'); parser.add_argument('--proof', type=Path); args = parser.parse_args()
    if args.source_only:
        print(json.dumps({'source_packet': source_packet(), 'service_templates': templates()}))
    elif args.seal_held:
        if args.proof is None:
            raise ValueError('Qualified source proof required')
        print(json.dumps(seal(args.proof)))
    else:
        print('{"status":"DEFAULT_OFF","GPU_HTTP_framework_rollout_calls":0}')


if __name__ == '__main__':
    main()
