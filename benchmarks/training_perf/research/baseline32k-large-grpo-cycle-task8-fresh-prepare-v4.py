"""Fresh original task8 metadata; preserve failed setup outputs and all seeds."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def link(path):
    return dict(path=str(path), sha256=sha(path))


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
    return link(path)


def main():
    assert os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    service = __import__('baseline32k-large-grpo-cycle-task8-service-v2')
    worker = __import__('baseline32k-large-grpo-cycle-task8-supervisor_v2-v3')
    prefix = worker.names(0)
    old = json.loads((HERE / (prefix + '-preparation-v2.json')).read_text())
    failure_job = HERE.parents[2] / 'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-TRAIN8-collection-v3'
    failure = json.loads((failure_job / 'worker/collection-phase/worker/result.json').read_text())
    assert failure['attempt_results'] == [] and failure['episode_directory'] is None
    assert all(failure['closures'][name]['terminal']['main_pid'] == 0 for name in ('acting', 'summary'))
    templates = {}
    for name, role, identity, port in (
        ('acting', 'actor', 'RESUMHEADPP1TRAIN8REQUESTS7505E0BASE32KOCT11B', 8081),
        ('summary', 'compactor', 'RESUMFROZENTRAIN8REQUESTS7505E0BASE32KOCT11B', 8082)):
        manifest = service.build(role, identity, port, False)
        assert not Path(manifest['resource_request']['artifact_root']).exists()
        assert not Path(manifest['private_TMP']).exists()
        templates[name] = write(HERE / (prefix + '-' + name + '-held-service-template-v4.json'), manifest)
    sources = {**old['source_sha256'], str(Path(__file__).resolve()): sha(__file__),
        str(Path(worker.__file__)): sha(worker.__file__), **{item['path']: item['sha256'] for item in templates.values()}}
    old.update(service_templates=templates, worker=link(Path(worker.__file__)),
        episode_id='GRPO31TRAIN8REQUESTS7505E0BASE32KOCT11B',
        command=['/usr/bin/python3', str(Path(worker.__file__)), '--run', '--plan',
            str(HERE / (prefix + '-admitted-plan-v4.json')), '--output', '{output}'],
        prior_zero_attempt_collection_failure=link(failure_job / 'worker/collection-phase/worker/result.json'),
        prior_counter_setup_failure=link(failure_job / 'worker/pm/acting-and-summary-epoch0-gpu0/capture.jsonl'),
        all_six_seeds_still_pending=True, no_original_outcome_or_reward_repeated=True,
        source_sha256=dict(sorted(sources.items())))
    assert worker.prescribed_gate(old)['pending_attempt_indices'] == list(range(6))
    namespace = worker.prepared(0)
    assert namespace['PREPARATION'] == HERE / (prefix + '-preparation-v4.json')
    assert namespace['__file__'] == worker.__file__
    plan_link = write(HERE / (prefix + '-preparation-v4.json'), old)
    mf = json.loads((HERE / (prefix + '-manifest-preparation-v2.json')).read_text())
    mf.update(label='baseline32k_large_grpo_requests7505_epoch0_v4', command=old['command'],
        source_sha256={**sources, plan_link['path']: plan_link['sha256']})
    manifest_link = write(HERE / (prefix + '-manifest-preparation-v4.json'), mf)
    print(json.dumps(dict(default_off=True, original_phase_PREP=plan_link,
        original_phase_manifest_PREP=manifest_link, genuine_original_seeds_pending=6,
        original_source_inverse_outside_AP_path=True, GPU_Docker_HTTP_calls=0)))


if __name__ == '__main__': main()
