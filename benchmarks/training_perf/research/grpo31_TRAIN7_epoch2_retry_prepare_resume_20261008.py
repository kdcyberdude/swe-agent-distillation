"""Actual-builder qualified append-only epoch2 retry; no service dispatch."""
import copy
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import grpo31_TRAIN7_supervisor_v3_resume_20261008 as worker
import grpo31_TRAIN7_readout_v5_resume_20261008 as reader
from grpo31_TRAIN7_CPU_proof_resume_20261008 import bound, require

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo31-TRAIN7-independent-epoch2-resume-20261008'
FAILED = HERE.parents[2] / 'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_TRAIN7_fastapi13786_epoch2_resume_20261008_v2'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def link(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return link(path)


def source_prefix_proof(plan, namespace, queue_cores):
    observed = dict(writes=[], preflights=[], resource=[], lifetimes=[])
    class PassivePath(type(Path())):
        def mkdir(self, *args, **kwargs): pass
    class StopBeforeLaunch(BaseException): pass
    lifetime = namespace['lifetime_gate']
    def boundary(*args, **kwargs):
        observed['lifetimes'].append(lifetime(*args, **kwargs))
        raise StopBeforeLaunch('SOURCE_ONLY_AFTER_ACTUAL_BOTH_SERVICE_BUILD_EQUALITIES')
    d = SimpleNamespace(**{key: value for key, value in vars(namespace['d']).items() if not key.startswith('__')})
    d.write = lambda path, value: observed['writes'].append((str(path), value))
    d.preflight = lambda path, role: observed['preflights'].append((str(path), role))
    actual_sha = d.sha
    def passive_sha(path):
        if Path(path).exists(): return actual_sha(path)
        require(Path(path).name == 'manifest.json' and any(name == str(path) for name, _ in observed['writes']), 'Explicit passive manifest only')
        return 'SOURCE_FIXTURE_NOT_ACTUAL_ADMISSION_SHA'
    d.sha = passive_sha
    passive_resource = SimpleNamespace(RLIMIT_AS=resource.RLIMIT_AS,
        setrlimit=lambda *args: observed['resource'].append(args),
        getrlimit=lambda _: (4 * 2**30, 4 * 2**30), getrusage=resource.getrusage, RUSAGE_SELF=resource.RUSAGE_SELF)
    passive_os = SimpleNamespace(**{key: value for key, value in vars(os).items() if not key.startswith('__')})
    passive_os.sched_getaffinity = lambda _: set(queue_cores)
    passive_os.sched_setaffinity = lambda *_: None
    class PassiveSocket:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def bind(self, address): require(address[0] == '127.0.0.1', 'Original local address')
    support = SimpleNamespace(Ops=lambda: SimpleNamespace(show=lambda _: {'ActiveState': 'inactive'}))
    execute = bound(namespace['execute'], dict(resource=passive_resource, Path=PassivePath, d=d, os=passive_os,
        support=lambda: (support, None), socket=SimpleNamespace(socket=PassiveSocket), lifetime_gate=boundary,
        queue_admission=lambda *_: (plan, {'source_fixture_only': True})))
    try:
        execute(PassivePath('/SOURCE_ONLY_TRAIN7_EPOCH2_RETRY'), HERE / (PREFIX + '-admitted-plan-v4.json'))
    except ValueError as exc:
        require(str(exc) == 'Bounded genuine phase failed; retained failure cannot qualify full cycle', 'Only explicit prelaunch stopping boundary')
    else:
        raise ValueError('Original body must stop before any service launch')
    result = next(value for path, value in observed['writes'] if path.endswith('/result.json'))
    require(result['error']['type'] == 'StopBeforeLaunch' and result['service_launch_monotonic'] == {}
        and result['closures'] == {} and result['attempt_results'] == []
        and len(result['service_manifests']) == len(observed['preflights']) == 2
        and observed['resource'] == [(resource.RLIMIT_AS, (4 * 2**30, 4 * 2**30))],
        'Actual original prefix/resource/full template equality gates must complete before launch boundary')
    return {'actual_original_execute_both_service_build_equalities_passed': True,
        'service_manifests': result['service_manifests'], 'CPU_affinity': queue_cores,
        'ACTING_CPUs': queue_cores[:8], 'SUMMARY_CPUs': queue_cores[8:16],
        'episode_CPUs': queue_cores[16:18], 'controller_CPU': queue_cores[20],
        'side_effects_preflight_ownership_sockets_writes_and_launch_explicitly_passive': True}


def prepare():
    began = time.monotonic()
    require(list(os.sched_getaffinity(0)) == [45] and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Root CPU45 source-only allocation')
    failed = read(FAILED / 'worker/result.json')
    require(read(FAILED / 'receipt.json')['exit_code'] == 1 and failed['completed'] is False
        and failed['error'] == {'type': 'ValueError', 'message': 'Fresh exact service template differs'}
        and failed['service_manifests'] == failed['service_owners'] == {}, 'Retain exact prelaunch failure; no rollout started')
    namespace = worker.prepared(2)
    service = namespace['service']
    mismatch = []
    templates = {}
    fresh = []
    for role, kind, stem, port in [('acting', 'actor', 'RESUMHEADPP1TRAIN7FASTAPI13786E2OCT08', 8081),
            ('summary', 'compactor', 'RESUMFROZENTRAIN7FASTAPI13786E2OCT08', 8082)]:
        original = read(HERE / (PREFIX + '-' + role + '-held-service-template-v1.json'))
        actual_old = service.build(kind, stem + 'A', port, False)
        keys = [key for key in original if original[key] != actual_old[key]]
        require(keys == ['private_TMP'], 'Only the independently observed hashed private TMP mismatch')
        mismatch.append({'role': role, 'field': 'private_TMP', 'cloned': original['private_TMP'],
            'actual_builder': actual_old['private_TMP'], 'original_E2_artifact_absent': not Path(actual_old['resource_request']['artifact_root']).exists(),
            'original_actual_private_TMP_absent': not Path(actual_old['private_TMP']).exists()})
        built = service.build(kind, stem + 'B', port, False)
        require(not Path(built['resource_request']['artifact_root']).exists() and not Path(built['private_TMP']).exists(), 'Fresh intended retry identity/TMP')
        templates[role] = write(HERE / (PREFIX + '-' + role + '-held-service-template-v2.json'), built)
        fresh.append({'role': role, 'id': built['id'], 'artifact': built['resource_request']['artifact_root'],
            'private_TMP': built['private_TMP'], 'artifact_and_TMP_absent': True, 'port': port})
    mismatch_receipt = write(HERE / (PREFIX + '-v2-template-mismatch-receipt-v1.json'),
        dict(schema='grpo31_TRAIN7_epoch2_template_mismatch_receipt_v1', failed_queue_receipt=link(FAILED / 'receipt.json'),
            failed_actual_phase=link(FAILED / 'worker/result.json'), actual_builder_differences=mismatch,
            fresh_retry_namespace=fresh, old_packets_preserved=True,
            private_TMP_derivation='Original private_tmp hashes the service identity; literal string renaming does not recompute that hash.',
            no_original_service_or_rollout_started=True))
    plan = read(HERE / (PREFIX + '-preparation-v2.json'))
    sources = {**plan['source_sha256'], **read(HERE / (PREFIX + '-admitted-plan-v3.json'))['source_sha256']}
    plan.update(worker=link(Path(worker.__file__).resolve()), service_templates=templates,
        episode_id='GRPO31TRAIN7FASTAPI13786E2OCT08B',
        command=['/usr/bin/python3', str(Path(worker.__file__).resolve()), '--run', '--plan',
            str(HERE / (PREFIX + '-admitted-plan-v4.json')), '--output', '{output}'],
        prospective_readouts={mode: str(HERE / (PREFIX + '-readout-' + mode + '-preparation-v5.json'))
            for mode in ('audit', 'chunk', 'join')})
    require(not (namespace['d'].LAB / 'experiments' / plan['episode_id']).exists(), 'Fresh retry episode namespace')
    prefix_gate = worker.prior.prescribed_gate(plan)
    body_proof = source_prefix_proof(plan, namespace, list(range(5, 26)))
    for role, value in body_proof['service_manifests'].items():
        require(value == dict(read(templates[role]['path']), root_authorized_once=True), 'Both actual intended builder outputs match exactly')
    reader_namespace = reader.prepared(2)
    proof = write(HERE / (PREFIX + '-retry-v3-CPU-source-proof-v1.json'),
        dict(schema='grpo31_TRAIN7_epoch2_retry_source_proof_v1', status='PASS',
            mismatch_receipt=mismatch_receipt, actual_prefix_gate=prefix_gate, actual_prelaunch_body=body_proof,
            worker_metadata_inverse_seams=namespace['_epoch2_retry_metadata_seams'],
            reader_GPU_routes={key: str(reader_namespace[key]) for key in ('GPU_PLAN', 'GPU_PREP', 'MANIFEST_PREP', 'JOB')},
            original_math_density_thresholds_masks_owner_lifetimes_and_resource_caps_unchanged=True,
            actual_queue_affinity_must_be_observed_again=True, source_proof=link(Path(__file__).resolve()),
            CPU_resources=dict(affinity=[45], math_threads=1, wall_seconds=time.monotonic()-began,
                peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                AS_bytes=resource.getrlimit(resource.RLIMIT_AS)[0], GPU_HTTP_Docker_calls=0)))
    for item in [*templates.values(), mismatch_receipt, proof, link(Path(worker.__file__).resolve()),
            link(Path(reader.__file__).resolve()), link(Path(__file__).resolve()), link(FAILED/'receipt.json'),
            link(FAILED/'worker/result.json'), link(HERE/(PREFIX+'-admitted-plan-v3.json')),
            link(HERE/(PREFIX+'-manifest-v2.json'))]:
        sources[item['path']] = item['sha256']
    plan.update(CPU_proof=proof, source_sha256=dict(sorted(sources.items())))
    prep = write(HERE / (PREFIX + '-preparation-v3.json'), plan)
    mf = read(HERE / (PREFIX + '-manifest-preparation-v2.json'))
    mf.update(label='grpo31_TRAIN7_fastapi13786_epoch2_resume_20261008_v3', command=plan['command'],
        source_sha256={**plan['source_sha256'], prep['path']: prep['sha256']})
    manifest = write(HERE / (PREFIX + '-manifest-preparation-v3.json'), mf)
    cpus = {}
    for mode in ('audit', 'chunk', 'join'):
        cpu = read(HERE / (PREFIX + '-readout-' + mode + '-preparation-v4.json'))
        cpu.update(CPU_proof=proof, reader=link(Path(reader.__file__).resolve()),
            GPU_exact_manifest_path=str(HERE / (PREFIX + '-manifest-v3.json')),
            GPU_exact_admitted_plan_path=str(HERE / (PREFIX + '-admitted-plan-v4.json')),
            source_sha256={**plan['source_sha256'], prep['path']: prep['sha256'], manifest['path']: manifest['sha256']},
            command=['/usr/bin/python3', str(Path(reader.__file__).resolve()), '--run', '--mode', mode, '--epoch', '2',
                '--plan', '{root_earned_exact_admitted_plan}', '--output', '{root_append_only_actual_output}'])
        cpus[mode] = write(HERE / (PREFIX + '-readout-' + mode + '-preparation-v5.json'), cpu)
    print(json.dumps({'GPU_preparation': prep, 'GPU_manifest_preparation': manifest,
        'CPU_preparations': cpus, 'CPU_source_proof': proof, 'mismatch_receipt': mismatch_receipt,
        'source_count_plan': len(plan['source_sha256']), 'source_count_manifest': len(mf['source_sha256'])}))


if __name__ == '__main__':
    prepare()
