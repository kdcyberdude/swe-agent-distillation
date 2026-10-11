"""Held epoch2 metadata from root's actual original0–4 CURRENT prefix."""
import argparse
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def link(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, 'sha256').hexdigest())


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
    return link(path)


def prepare(group_path, review_path):
    assert os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    worker = __import__('baseline32k-large-grpo-cycle-task8-supervisor_v2-v7')
    service = __import__('baseline32k-large-grpo-cycle-task8-service-v2')
    group = json.loads(group_path.read_text())
    assert group['schema'] == 'grpo31_TRAIN_stable_policy_epoch_group_v1'
    assert group['instance_id'] == 'requests_7505' and group['completed_attempts'] == 5 and group['pending_attempts'] == 1
    assert group['optimizer_admission'] is False and group['records'] is None
    assert [row['rollout_index'] for row in group['episodes']] == [0,1,2,3,4]
    assert [row['seed'] for row in group['episodes']] == [2026092900,2026092901,2026092902,2026092903,2026092904]
    prefix = worker.names(2)
    old_path = HERE/(worker.names(0)+'-preparation-v5.json')
    old = json.loads(old_path.read_text())
    templates = {}
    for name, role, identity, port in (
        ('acting','actor','RESUMHEADPP1TRAIN8REQUESTS7505E2BASE32KOCT11F',8081),
        ('summary','compactor','RESUMFROZENTRAIN8REQUESTS7505E2BASE32KOCT11F',8082)):
        manifest = service.build(role, identity, port, False)
        assert not Path(manifest['resource_request']['artifact_root']).exists()
        assert not Path(manifest['private_TMP']).exists()
        templates[name] = write(HERE/(prefix+'-'+name+'-held-service-template-v8.json'), manifest)
    retained = dict(**link(group_path), source_admission=link(review_path))
    sources = {**old['source_sha256'], str(old_path):link(old_path)['sha256'],
        str(Path(__file__).resolve()):link(__file__)['sha256'], str(Path(worker.__file__)):link(worker.__file__)['sha256'],
        **{item['path']:item['sha256'] for item in templates.values()},
        retained['path']:retained['sha256'], retained['source_admission']['path']:retained['source_admission']['sha256']}
    old.update(epoch_index=2, bounded_attempt_index=5, initial_completed_attempts=5,
        pending_attempt_indices=[5], prior_partial_group=retained, service_templates=templates,
        worker=link(worker.__file__), episode_id='GRPO31TRAIN8REQUESTS7505E2BASE32KOCT11F',
        command=['/usr/bin/python3',str(Path(worker.__file__)),'--run','--plan',str(HERE/(prefix+'-admitted-plan-v8.json')),'--output','{output}'],
        all_six_seeds_still_pending=False, no_original_outcome_or_reward_repeated=True,
        source_sha256=dict(sorted(sources.items())))
    assert worker.prescribed_gate(old)['pending_attempt_indices'] == [5]
    prepared = worker.prepared(2)
    assert prepared['PREPARATION'] == HERE/(prefix+'-preparation-v8.json')
    assert prepared['__file__'] == worker.__file__
    plan = write(HERE/(prefix+'-preparation-v8.json'),old)
    manifest = json.loads((HERE/(worker.names(0)+'-manifest-preparation-v5.json')).read_text())
    manifest.update(label='baseline32k_large_grpo_requests7505_epoch2_v8',command=old['command'],
        source_sha256={**sources,plan['path']:plan['sha256']})
    result = write(HERE/(prefix+'-manifest-preparation-v8.json'),manifest)
    print(json.dumps(dict(default_off=True,original_phase_PREP=plan,original_phase_manifest_PREP=result,
        retained_attempts=[0,1,2,3,4],pending_attempts=[5],GPU_Docker_HTTP_calls=0)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true'); parser.add_argument('--closed-prefix-group',type=Path)
    parser.add_argument('--prefix-source-review',type=Path); args = parser.parse_args()
    if args.run: prepare(args.closed_prefix_group.resolve(),args.prefix_source_review.resolve())
    else: print('{"default_off":true,"actual_prefix_group_and_root_review_required":true,"GPU_Docker_framework_calls":0}')
