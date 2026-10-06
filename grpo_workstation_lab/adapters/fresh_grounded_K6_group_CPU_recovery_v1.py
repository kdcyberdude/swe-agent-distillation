"""Finalize the same six saved graded attempts after the demonstrated CPU error."""
import argparse
import json
from pathlib import Path

import fresh_grounded_K6_capture_CPU_recovery_v1 as recovery
from resum_grpo_training_v1 import records_from_binding

c = recovery.original.c


def complete_binding(manifest, episodes, manifest_path):
    c.require(len(episodes) == 6 and [item['rollout_index'] for item in episodes] == list(range(6))
        and all(item['status'] == 'complete' for item in episodes)
        and [item['seed'] for item in episodes] == [row['seed'] for row in manifest['episodes']]
        and len({item['rollout_id'] for item in episodes}) == 6
        and len({tuple(item['snapshot_identity']) for item in episodes}) == 1
        and len({(item['grader_version'], item['grader_image_id']) for item in episodes}) == 1,
        'All six original complete independently reset attempts must remain')
    request_ids = [request for item in episodes for request in item['request_ids']]
    c.require(len(request_ids) == len(set(request_ids)), 'Original request identity reused across attempts')
    checkpoint = manifest['binding']['policy']['checkpoint']
    c.require(all(item['policy_checkpoint'] == checkpoint for item in episodes), 'Original actor policy changed')
    cases = [dict(case) for item in episodes for case in item['all_agent_cases']]
    for index, case in enumerate(cases):
        case['segment_index'] = index
    return {'synthetic': False, 'partition': 'train', 'validation_only': False, 'planned_rollouts': 6,
        'instance_id': manifest['instance_id'], 'policy_version': manifest['binding']['policy']['version'],
        'checkpoint_id': checkpoint, 'total_raw_agent_calls': len(cases),
        'total_raw_agent_actions': sum(item['all_agent_actions'] for item in episodes),
        'episodes': [{**{key: value for key, value in item.items() if key != 'all_agent_cases'},
            'failure_counted': not item['resolved']} for item in episodes], 'all_agent_cases': cases,
        'manifest_sha256': c.sha(manifest_path),
        'legacy_development_exposure_preserved': manifest['legacy_development_exposure_preserved']}


def recover_group(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    manifest = c.load(manifest_path)
    terminal = c.load(manifest_path.parent / 'result.json')
    c.require(terminal['status'] == 'incomplete_capture' and terminal['planned_attempts'] == 6
        and terminal['terminal_attempts'] == 6 and len(terminal['episodes']) == 6
        and [item['rollout_index'] for item in terminal['episodes']] == list(range(6)),
        'Original collector must preserve all six terminal attempts before CPU finalization')
    recovery.original.parent.parent.verify_pins(manifest['source_sha256'])
    episodes = [recovery.recover(manifest_path, index) for index in range(6)]
    group = complete_binding(manifest, episodes, manifest_path)
    group['original_collection_result'] = {'path': str(manifest_path.parent / 'result.json'),
        'sha256': c.sha(manifest_path.parent / 'result.json'), 'all_six_original_errors_preserved': True}
    group['CPU_recovery_producer'] = {'path': str(Path(__file__)), 'sha256': c.sha(__file__)}
    records = records_from_binding(group, manifest['source_model_sha256'])
    output = manifest_path.parent / 'CPU_recovery_v1'
    output.mkdir(mode=0o700)
    create = recovery.original.parent.p.create
    group_path = output / 'complete_group_binding_v1.json'
    create(group_path, group)
    prepared = output / 'prepared_rollouts.json'
    create(prepared, records)
    direct = {str(manifest_path): c.sha(manifest_path),
        str(Path(__file__)): c.sha(__file__), str(Path(recovery.__file__)): c.sha(recovery.__file__),
        str(manifest_path.parent / 'result.json'): c.sha(manifest_path.parent / 'result.json')}
    for item in episodes:
        direct.update(item['raw_source_sha256'])
        error = item['original_collection_error_preserved']
        direct[error['path']] = error['sha256']
        cleanup = Path(error['path']).parent / 'parent_owned_Docker_cleanup_v1.json'
        direct[str(cleanup)] = c.sha(cleanup)
    create(output / 'preparation_proof.json', {'schema_version': 1,
        'kind': 'resum_grpo_training_preparation_v1', 'source_model_sha256': manifest['source_model_sha256'],
        'output_sha256': c.sha(prepared), 'evaluation_contract_sha256': c.sha(c.LAB / 'configs/evaluation_contract_v2.json'),
        'learner_compatible': True, 'bound_source_graph_verified_once': True,
        'all_six_original_attempts_still_denominator': True,
        'complete_group_binding': {'path': str(group_path), 'sha256': c.sha(group_path)},
        'direct_source_sha256': direct, 'optimizer_admission': False})
    result = {'kind': 'fresh_grounded_TRAIN_K6_CPU_recovery_v1', 'status': 'complete_capture',
        'planned_attempts': 6, 'terminal_attempts': 6, 'retry_count': 0,
        'original_CPU_collection_errors_preserved': 6,
        'failure_attempts_including_unresolved': sum(not item['resolved'] for item in episodes),
        'actual_compactions': sum(item['actual_compactions'] for item in episodes),
        'all_agent_calls': group['total_raw_agent_calls'], 'all_agent_actions': group['total_raw_agent_actions'],
        'original_rewards': [item['reward'] for item in episodes], 'optimizer_admission': False,
        'new_HTTP_requests': 0, 'new_rollouts': 0, 'output_directory': str(output)}
    create(output / 'result.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    print(json.dumps(recover_group(parser.parse_args().manifest)))
