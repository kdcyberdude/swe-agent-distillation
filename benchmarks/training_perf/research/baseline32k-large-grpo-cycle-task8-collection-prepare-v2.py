"""Prepare the unchanged original TRAIN8 actor epoch; never dispatch services."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'baseline32k-large-grpo-cycle-task8-'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def link(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return link(path)


def read(path):
    return json.loads(Path(path).read_text())


def main():
    assert os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    began = time.monotonic()
    routes = __import__(PREFIX + 'routes-v2')
    selected = HERE / 'baseline32k-large-grpo-cycle-task8-selection-v3.json'
    original = HERE / 'grpo31-base-remaining-independent-TRAIN-resume-20261008-source-packet-v2.json'
    packet = read(original)
    current_full_hash = HERE / 'baseline32k-large-grpo-cycle-model-full-content-v1.json'
    content = read(current_full_hash)
    assert content['status'] == 'pass' and content['original_full_hash_matches'] and content['stable_identity']
    packet['retained_full_hash_receipt'] = link(current_full_hash)
    packet['source_sha256'][str(current_full_hash.relative_to(ROOT))] = sha(current_full_hash)
    deferred = []
    for relative, digest in packet['source_sha256'].items():
        path = ROOT / relative
        if path.stat().st_size > 16 * 2**20:
            deferred.append(dict(path=str(path), sha256=digest, bytes=path.stat().st_size))
        else:
            assert sha(path) == digest, 'Frozen original actor source changed: ' + relative
    own = [Path(__file__).resolve(), HERE / (PREFIX + 'routes-v2.py'), selected,
           HERE / (PREFIX + 'site-v2/sitecustomize.py'), *[HERE / name for name in routes.NAMES.values()]]
    own += [HERE / name for name in routes.SOURCES]
    packet['source_sha256'].update({str(path.relative_to(ROOT)): sha(path) for path in own})
    packet.update(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        independently_prescribed_TRAIN_group=link(selected), original_task6_source_packet=link(original),
        task_number=8, instance_id='requests_7505', actual_TRAIN_outcomes_read=False,
        prior_rewards_or_optimizer_or_exports_reused=False,
        scope='Canonical original TRAIN8 requests_7505, initial BASE/six original seeds and original objective. Source/reset/grader controls reused only within scope. Actual current service owners/capacity/action q/rewards and complete learner cycle remain pending.',
        deferred_large_unchanged_pins=deferred)
    packet_link = write(HERE / (PREFIX + 'source-packet-v2.json'), packet)
    service = __import__(PREFIX + 'service-v2')
    worker = __import__(PREFIX + 'supervisor_v2-v2')
    reader = __import__(PREFIX + 'readout_v3-v2')
    templates = {}
    identities = [('acting', 'actor', 'RESUMHEADPP1TRAIN8REQUESTS7505E0BASE32KOCT11A', 8081),
                  ('summary', 'compactor', 'RESUMFROZENTRAIN8REQUESTS7505E0BASE32KOCT11A', 8082)]
    for name, role, identity, port in identities:
        manifest = service.build(role, identity, port, False)
        assert not Path(manifest['resource_request']['artifact_root']).exists()
        assert not Path(manifest['private_TMP']).exists()
        templates[name] = write(HERE / (worker.names(0) + '-' + name + '-held-service-template-v1.json'), manifest)
    old_prefix = 'grpo31-TRAIN7-independent-epoch0-resume-20261008'
    plan = read(HERE / (old_prefix + '-preparation-v2.json'))
    for field in ('CPU_proof', 'reused_original_route_CPU_proof', 'reused_original_archive_CPU_proof',
                  'held_metadata_predecessor', 'pending_prerequisite_before_dispatch'):
        plan.pop(field, None)
    sources = dict(plan['source_sha256'])
    sources.update({str(ROOT / name): digest for name, digest in packet['source_sha256'].items()})
    sources.update({packet_link['path']: packet_link['sha256'],
                    **{item['path']: item['sha256'] for item in templates.values()}})
    prefix = worker.names(0)
    plan.update(task=dict(task_number=8, instance_id='requests_7505', partition='train'),
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        independently_prescribed_TRAIN_group=link(selected), source_packet=packet_link,
        worker=link(Path(worker.__file__)), service_templates=templates,
        episode_id='GRPO31TRAIN8REQUESTS7505E0BASE32KOCT11A',
        epoch_index=0, bounded_attempt_index=0, initial_completed_attempts=0,
        pending_attempt_indices=list(range(6)), completed_attempts_reused=0,
        source_prespecified_trigger='Root-requested canonical progression after retained invalid task7; unchanged original PREVIOUS_TASK7 selector reads no outcomes.',
        actual_TRAIN_outcomes_read=False, original_successful_episodes_are_not_repeated=True,
        command=['/usr/bin/python3', str(Path(worker.__file__)), '--run', '--plan',
                 str(HERE / (prefix + '-admitted-plan-v3.json')), '--output', '{output}'],
        prospective_readouts={mode: str(HERE / (prefix + '-readout-' + mode + '-preparation-v3.json'))
                             for mode in ('audit', 'chunk', 'join')},
        actual_task8_grader_control=link(ROOT / 'benchmarks/results/training_perf/baseline32k-large-grpo-task8-grader-v1/result.json'),
        exact_source_seams='Existing original TRAIN route compiler reused. Task number/ID, canonical prespec, source metadata, fresh service/episode/TMP/job paths only; sampler/objective/limits/q/rewards/grader/owner rules unchanged.',
        source_sha256=dict(sorted(sources.items())))
    gate = worker.prescribed_gate(plan)
    namespace = worker.prepared(0)
    assert gate['completed_attempts_before_epoch'] == 0 and gate['pending_attempt_indices'] == list(range(6))
    assert namespace['d'].PLAN == Path(packet_link['path']) and namespace['service'].__file__ == service.__file__
    proof = write(HERE / (PREFIX + 'collection-source-proof-v1.json'), dict(
        status='ORIGINAL_TRAIN8_ROUTES_COMPILE_AND_CANONICAL_GATE_PASS', proof_source=link(__file__),
        source_route_compiler=link(HERE / (PREFIX + 'routes-v2.py')), original_route_compiler=link(routes.ORIGINAL),
        source_tree_inverses={name: routes.routed_tree(target)[1] for name, target in routes.NAMES.items()},
        original_pending_prefix_gate=gate, actual_full_builder_templates=templates,
        private_TMP_recomputed_by_original_builder=True, no_original_episode_service_or_socket_started=True,
        GPU_HTTP_Docker_framework_calls=0, stale_task7_outcomes_not_relabelled=True,
        deferred_large_unchanged_pins=deferred, seconds=time.monotonic()-began,
        actual_recipe_numerical_quality_or_performance_qualified=False))
    plan.update(CPU_proof=proof, source_sha256={**plan['source_sha256'], proof['path']: proof['sha256']})
    prepared = write(HERE / (prefix + '-preparation-v2.json'), plan)
    manifest = read(HERE / (old_prefix + '-manifest-preparation-v2.json'))
    manifest.update(label='baseline32k_large_grpo_requests7505_epoch0_v1', command=plan['command'],
        default_off=True, dispatch_admitted=False, dispatch_allowed=False,
        source_sha256={**plan['source_sha256'], prepared['path']: prepared['sha256']})
    mf = write(HERE / (prefix + '-manifest-preparation-v2.json'), manifest)
    cpus = {}
    for mode in ('audit', 'chunk', 'join'):
        control = read(HERE / (old_prefix + '-readout-' + mode + '-preparation-v3.json'))
        control.update(reader=link(Path(reader.__file__)), CPU_proof=proof,
            GPU_exact_manifest_path=str(HERE / (prefix + '-manifest-v2.json')),
            GPU_exact_admitted_plan_path=str(HERE / (prefix + '-admitted-plan-v3.json')),
            source_sha256={**plan['source_sha256'], prepared['path']: prepared['sha256'], mf['path']: mf['sha256']},
            command=['/usr/bin/python3', str(Path(reader.__file__)), '--run', '--mode', mode,
                     '--epoch', '0', '--plan', '{root_earned_exact_admitted_plan}', '--output', '{root_append_only_actual_output}'])
        cpus[mode] = write(HERE / (prefix + '-readout-' + mode + '-preparation-v3.json'), control)
    print(json.dumps(dict(GPU_preparation=prepared, GPU_manifest_preparation=mf,
                         CPU_preparations=cpus, source_proof=proof,
                         default_off=True, dispatch_admitted=False, GPU_Docker_calls=0)))


if __name__ == '__main__':
    main()
