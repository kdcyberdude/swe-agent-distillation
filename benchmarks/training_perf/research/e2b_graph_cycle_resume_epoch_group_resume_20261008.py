"""Typed same-initial-policy prefix binding; never synthesizes an actor epoch."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLICY_FIELDS = ('base_model', 'precision', 'config_sha256', 'policy_version', 'policy_checkpoint',
                 'base_checkpoint_sha256', 'snapshot_sha256', 'adapter_sha256', 'sampler_contract',
                 'head_dtype', 'arithmetic_mode', 'optimization_protocol')
SEEDS = list(range(731731, 731737))
EARNED_READOUT_SHA = '52064769c80bbf963ebaf61fac3844a65f38a009e7414ed68758075437e7d715'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pinned(link):
    require(sha(link['path']) == link['sha256'], 'Immutable prefix link changed')
    return json.loads(Path(link['path']).read_text())


def policy(identity):
    return {key: identity[key] for key in POLICY_FIELDS}


def geometry(row, index, identity, cycle_id):
    require(type(index) is int and 0 <= index < 6 and row['attempt_index'] == index
            and row['seed'] == SEEDS[index], 'Prescribed index/seed changed')
    require(row['actor_identity'] == identity and row['cycle_id'] == cycle_id,
            'Record relabelled to another actor epoch/cycle')
    require(row['task_id'] == 'fastapi_14301' and row['snapshot_sha256'] == identity['snapshot_sha256']
            and row['reset_observed'] is True and row['tool_attempt'] is True,
            'Original real TRAIN task/snapshot/reset/tool attempt required')
    require(type(row['reward']) in (int, float) and row['reward'] in (0, 1) and row['reward_source'].startswith('grader:'),
            'Original external binary grader reward required')
    require(row['policy_checkpoint'] == identity['policy_checkpoint']
            and row['policy_version'] == identity['policy_version']
            and row['policy_base'] == identity['base_model'] and row['policy_precision'] == identity['precision']
            and row['base_checkpoint_sha256'] == identity['base_checkpoint_sha256'],
            'Record common initial policy bytes differ')
    require(0 < len(row['segments']) == len(row['density_calls']) == len(row['request_token_counts']) <= 8,
            'Every original acting call needs one density segment/count')
    intervals, actions = [], 0
    for segment, counts in zip(row['segments'], row['request_token_counts']):
        prompt, generated = counts['input_tokens'], counts['output_tokens']
        require(type(prompt) is int and prompt > 0 and type(generated) is int and 0 < generated <= 512
                and prompt + generated == len(segment['input_ids']) <= 32768,
                'Full context/action lengths changed or truncated')
        require(segment['action_mask'] == [False] * prompt + [True] * generated
                and all(type(x) is bool for x in segment['action_mask'])
                and len(segment['old_logprobs']) == prompt + generated
                and all(x is None for x in segment['old_logprobs'][:prompt])
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                        and x <= 0 for x in segment['old_logprobs'][prompt:]),
                'Original prompt masking or finite actual-q vector differs')
        intervals.append(segment['resum_segment_index'])
        actions += generated
    require(intervals[0] == 0 and intervals == sorted(intervals), 'Original compaction intervals differ')
    return {'attempt_index': index, 'seed': row['seed'], 'rollout_id': row['rollout_id'],
            'reset_id': row['environment_reset_id'], 'reward': row['reward'], 'calls': len(intervals),
            'actions': actions, 'maximum_full_tokens': max(len(s['input_ids']) for s in row['segments'])}


def earned_prefix(authority, expected_sha):
    require(sha(authority['path']) == authority['sha256'] == expected_sha == EARNED_READOUT_SHA,
            'Exact root-admitted graph-cycle failure readout required')
    report = pinned(authority)
    require(report['schema'] == 'e2b_graph_fullcycle_independent_readout_v2'
            and report['status'] == 'PARTIAL_GRAPH_CYCLE_FAILURE_RETAINED'
            and report['original_semantic_readout']['fresh_attempts_completed'] == 3
            and report['original_semantic_readout']['owned_cleanup_verified'] is True
            and report['original_semantic_readout']['error'] == 'ValueError: Learner input exceeds diagnostic8192 ceiling'
            and report['optimizer_updates'] is None and report['automatic_promotion'] is False,
            'Only the earned closed three-attempt prefix may be reused')
    job = Path(report['original_semantic_readout']['job'])
    cycle = job / 'worker/cycle'
    packet = json.loads((cycle / 'runtime-packet.json').read_text())
    rows, identity = [], None
    for index in range(3):
        path = cycle / f'attempt{index}/e2b-episode.json'
        row = json.loads(path.read_text())
        identity = row['actor_identity'] if identity is None else identity
        summary = geometry(row, index, identity, packet['cycle_id'])
        source_observation = report['original_semantic_readout']['observations'][index]
        require(summary['actions'] == source_observation['action_tokens']
                and summary['calls'] == source_observation['calls']
                and summary['reward'] == source_observation['reward'], 'Earned readout coverage changed')
        rows.append({**summary, 'record': {'path': str(path), 'sha256': sha(path)},
                     'epoch_id': authority['sha256'], 'actor_identity': identity})
    require(len({row['reset_id'] for row in rows}) == len({row['rollout_id'] for row in rows}) == 3,
            'Earned record duplication')
    return {'schema': 'e2b_graph_same_initial_policy_partial_epoch_group_v1',
            'authority': authority, 'logical_cycle_id': packet['cycle_id'], 'common_policy': policy(identity),
            'epochs': [{'epoch_id': authority['sha256'], 'authority': authority, 'actor_identity': identity,
                        'actual_GPU_receipt_failed_retained': True, 'closed_owned_cleanup_verified': True}],
            'records': rows, 'completed_indices': [0, 1, 2], 'pending_indices': [3, 4, 5],
            'pending_seeds': SEEDS[3:], 'all_six_records_complete': False,
            'learner_ceiling_admitted': False, 'optimizer_or_quality_qualified': False,
            'record_counting': 'Every completed original attempt occurs once; no fresh actor identity projection.'}


def validate_prefix(prefix):
    require(prefix['authority']['sha256'] == EARNED_READOUT_SHA
            and sha(prefix['authority']['path']) == EARNED_READOUT_SHA, 'Earned CPU authority changed')
    require(prefix['schema'] == 'e2b_graph_same_initial_policy_partial_epoch_group_v1'
            and prefix['completed_indices'] == [0, 1, 2] and prefix['pending_indices'] == [3, 4, 5]
            and prefix['pending_seeds'] == SEEDS[3:] and not prefix['all_six_records_complete']
            and not prefix['learner_ceiling_admitted'] and not prefix['optimizer_or_quality_qualified'],
            'Partial prefix cannot become a group/update admission')
    epochs = {e['epoch_id']: e for e in prefix['epochs']}
    require(len(epochs) == len(prefix['epochs']) == 1 and len(prefix['records']) == 3,
            'Exact earned prefix epoch/records required')
    require(prefix['epochs'][0]['authority'] == prefix['authority']
            and prefix['epochs'][0]['epoch_id'] == EARNED_READOUT_SHA, 'Forged epoch authority')
    resets, rollouts = set(), set()
    for index, entry in enumerate(prefix['records']):
        require(entry['attempt_index'] == index and entry['seed'] == SEEDS[index], 'Duplicate/missing/wrong prefix index')
        require(entry['epoch_id'] in epochs, 'Foreign epoch')
        epoch = epochs[entry['epoch_id']]
        require(epoch['closed_owned_cleanup_verified'] is True and entry['actor_identity'] == epoch['actor_identity']
                and policy(entry['actor_identity']) == prefix['common_policy'], 'Rebound identity/common policy changed')
        row = pinned(entry['record'])
        summary = geometry(row, index, entry['actor_identity'], prefix['logical_cycle_id'])
        require(all(entry[k] == value for k, value in summary.items()), 'Archived record summary changed')
        require(summary['reset_id'] not in resets and summary['rollout_id'] not in rollouts, 'Duplicate attempt/reset')
        resets.add(summary['reset_id'])
        rollouts.add(summary['rollout_id'])
    return prefix
