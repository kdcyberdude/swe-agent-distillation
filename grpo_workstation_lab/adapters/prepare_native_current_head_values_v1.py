"""Bind original on-policy HTTP calls to independent CURRENT head receipts."""
import argparse
import json
from pathlib import Path

import resum_grpo_training_native_value_v2 as learner


def prepare(provenance, binding_path):
    provenance, binding_path = Path(provenance).resolve(), Path(binding_path).resolve()
    proof = learner.plain_json.loads(provenance.read_text())
    prepared = provenance.parent / 'prepared_rollouts.json'
    group = learner.checked_link(proof['complete_group_binding'])
    rollouts = learner.validate_rollouts(prepared, group['policy_version'], proof['source_model_sha256'], 32768)
    learner.verify_preparation(prepared, provenance, proof['source_model_sha256'])
    if len({rollout.reward for rollout in rollouts}) == 1:
        return {'status': 'zero_variance_skip', 'optimizer_steps': 0, 'native_current_artifact_created': False}
    binding = learner.capture.validate_binding(learner.plain_json.loads(binding_path.read_text()))
    if binding['policy']['version'] != 'base':
        raise ValueError('Updated-policy head preparation requires an admitted adapter-byte witness')
    if (binding['policy']['version'] != group['policy_version']
        or binding['policy']['checkpoint'] != group['checkpoint_id']):
        raise ValueError('Independent head policy must be the original unchanged acting policy')
    output = provenance.parent / 'native_current_head_values_v1'
    output.mkdir(mode=0o700)
    rows, streams = {}, {}
    sources = {str(binding_path): learner.old.file_sha256(binding_path)}
    for episode in group['episodes']:
        paths = [Path(path) for path in episode['raw_source_sha256'] if Path(path).name == 'actual_http_calls.jsonl']
        if len(paths) != 1 or learner.old.file_sha256(paths[0]) != episode['raw_source_sha256'][str(paths[0])]:
            raise ValueError('Exact original HTTP stream required for each of six attempts')
        rows[episode['rollout_id']] = [row for row in learner.capture.rows(paths[0]) if row['request_kind'] == 'agent']
        sources[str(paths[0])] = learner.old.file_sha256(paths[0])
        streams[episode['rollout_id']] = {'path': str(paths[0]), 'sha256': sources[str(paths[0])]}
    cases = []
    for case in group['all_agent_cases']:
        row = rows[case['rollout_id']][case['episode_segment_index']]
        if (row['request_body_sha256'] != case['native_join']['raw_request_sha256']
            or row['response_body_sha256'] != case['native_join']['raw_response_sha256']
            or row['proxy_upstream_endpoint'] != binding['acting']['base_url']):
            raise ValueError('Independent head transport must be the exact original on-policy acting call')
        http = {**row, 'endpoint': row['proxy_upstream_endpoint'] + '/chat/completions',
            'original_HTTP_stream': streams[case['rollout_id']]}
        path = output / ('http-%04d.json' % case['segment_index'])
        with path.open('x') as stream:
            json.dump(http, stream, allow_nan=False); stream.write('\n')
        cases.append({'rollout_id': case['rollout_id'], 'episode_segment_index': case['episode_segment_index'],
            'density_mode': learner.HEAD_MODE, 'actual_HTTP': {'path': str(path), 'sha256': learner.old.file_sha256(path)}})
    serving = learner.ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/completion/serving.py'
    artifact = {'schema_version': 1, 'kind': 'resum_native_current_action_values_v1', 'status': 'complete',
        'complete_group_binding': proof['complete_group_binding'],
        'prepared_rollouts_sha256': learner.old.file_sha256(prepared),
        'base_checkpoint_sha256': proof['source_model_sha256'], 'policy_version': group['policy_version'],
        'policy_checkpoint': group['checkpoint_id'], 'binding': binding,
        'current_density_independently_recomputed': True, 'original_behavior_scores_replaced': False,
        'optimizer_steps_during_native_collection': 0, 'density_basis': learner.HEAD_MODE,
        'independent_second_backbone_claim': False, 'policy_unchanged_single_update_required': True,
        'source_sha256': {str(serving.relative_to(learner.ROOT)): learner.old.file_sha256(serving)},
        'original_HTTP_source_sha256': sources, 'cases': cases, 'optimizer_admission': False}
    candidate = output / 'native_current_values_candidate.json'
    with candidate.open('x') as stream:
        json.dump(artifact, stream, allow_nan=False); stream.write('\n')
    learner.verify_native_values(candidate)
    path = output / 'native_current_values.json'
    candidate.rename(path)
    return {'status': 'complete_independent_native_head_values', 'path': str(path),
        'sha256': learner.old.file_sha256(path), 'original_calls': learner._GROUP['calls'],
        'original_actions': learner._GROUP['actions'], 'optimizer_admission': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provenance', type=Path, required=True)
    parser.add_argument('--binding', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.provenance, args.binding)))
