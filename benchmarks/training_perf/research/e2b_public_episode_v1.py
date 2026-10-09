"""Thin E2B-only public-task episode adapter; the parent owns actor/capture leases.

No server, Docker or GPU work at import. This entry does not relax the shared
31B runner guards. A parent must install actual synchronous sampler capture,
qualify its actor, and bound the whole collection before calling collect_attempt.
"""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[3]
MODEL = 'gemma-4-E2B-it'
RUNNER = ROOT / 'benchmarks/run_one.py'
RUNNER_SHA = '83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863'
PARTITION = ROOT / 'grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for piece in iter(lambda: stream.read(2**20), b''):
            digest.update(piece)
    return digest.hexdigest()


def train_tasks():
    partitions = json.loads(PARTITION.read_text())['partitions']
    groups = {role: {task['instance_id'] for cluster in clusters for task in cluster['tasks']}
              for role, clusters in partitions.items()}
    return groups['train'] - set().union(*(groups[role] for role in ('test', 'validation', 'quarantine')))


def public_task(task):
    require(task['instance_id'] in train_tasks(), 'Fresh TRAIN task required; protected tasks cannot train')
    # Verifier patches/reference fixes never enter the acting callback.
    return {key: task[key] for key in ('instance_id', 'repo', 'created_at', 'problem_statement', 'hints_text') if key in task}


def segments_from_calls(calls, *, identity, rollout_id):
    require(bool(calls), 'No acting calls captured')
    segments, counts = [], []
    for call in calls:
        require(call['training_eligible'] is True and call['request_kind'] == 'agent'
                and call['policy_base'] == MODEL and call['policy_precision'] == 'bf16'
                and call['policy_version'] == identity['policy_version']
                and call['checkpoint_id'] == identity['policy_checkpoint']
                and call['served_model'] == identity['actor_alias'] and call['rollout_id'] == rollout_id,
                'Exact current E2B acting identity/capture required')
        prompt, actions, old = call['prompt_token_ids'], call['completion_token_ids'], call['selected_logprobs']
        require(isinstance(prompt, list) and prompt and isinstance(actions, list) and actions
                and len(actions) == len(old) and len(prompt) + len(actions) <= 32768
                and all(type(token) is int and token >= 0 for token in prompt + actions)
                and all(type(value) in (int, float) and math.isfinite(value) and value <= 0 for value in old),
                'Represented prompt/action IDs and original density must align within combined ceiling')
        require(type(call['segment_index']) is int and call['segment_index'] >= 0, 'Original interval index required')
        segments.append({'input_ids': prompt + actions, 'action_mask': [False]*len(prompt) + [True]*len(actions),
                         'old_logprobs': [None]*len(prompt) + old, 'resum_segment_index': call['segment_index']})
        counts.append({'input_tokens': len(prompt), 'output_tokens': len(actions)})
    intervals = [segment['resum_segment_index'] for segment in segments]
    require(intervals[0] == 0 and intervals == sorted(intervals), 'Original intervals must start at zero and remain ordered')
    return segments, counts


@contextmanager
def environment():
    updates = {'GRPO_LAB_BOUNDED_DOCKER': '1', 'GRPO_LAB_EXACT_CONTEXT': '1',
               'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
    previous = {key: os.environ.get(key) for key in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def collect_attempt(*, task_id, attempt_index, identity, cycle_id, seed, run_dir,
                    endpoint, capture_context, actor_gate):
    """Actual bounded public episode + real grader; parent supplies live HTTP capture.

    capture_context(run_dir) must write density-calls.json containing one actual
    sampler/terminal envelope for each training call. The cycle core validates
    those envelopes separately; absent capture cannot earn a rollout.
    """
    parsed = urlsplit(endpoint)
    require(parsed.scheme == 'http' and parsed.hostname == '127.0.0.1'
            and parsed.port in range(18080, 18086) and parsed.path == '/v1', 'Reserved local actor endpoint required')
    require(identity['base_model'] == MODEL and identity['precision'] == 'bf16'
            and type(identity['actor_alias']) is str and bool(identity['actor_alias']) and identity['actor_alias'] != MODEL
            and cycle_id and type(attempt_index) is int
            and 0 <= attempt_index < 6 and type(seed) is int, 'Explicit fresh E2B K6 identity required')
    require(sha(RUNNER) == RUNNER_SHA, 'Shared runner source changed')
    require(actor_gate(identity) is True, 'Parent must verify the current frozen actor epoch')
    sys.path.insert(0, str(ROOT / 'benchmarks'))
    spec = importlib.util.spec_from_file_location('_e2b_public_runner', RUNNER)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    task = runner.load_task(task_id)
    acting_task = public_task(task)
    snapshot = ROOT / 'data/snapshots' / (task_id + '.tgz')
    require(sha(snapshot) == identity['snapshot_sha256'], 'Original task snapshot changed')
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    rollout_id = f'{cycle_id}-attempt{attempt_index}'
    started = time.monotonic()
    with environment():
        workspace = runner.start_workspace(acting_task, run_dir)
        head = runner.command(['git', 'rev-parse', 'HEAD'], cwd=workspace)
        require(head.returncode == 0 and head.stdout.strip() == task['base_commit'], 'Fresh task reset differs from original commit')
        with capture_context(run_dir):
            episode = runner.run_mini(acting_task, 'mini-swe-agent', MODEL, endpoint, 32768,
                workspace, run_dir, tokenize_base=endpoint, history_mode='summary',
                max_output_tokens=512, temperature=1., top_p=1., seed=seed, max_steps=2,
                tool_timeout_seconds=30, compaction_threshold=16384, summary_max_tokens=512,
                capture_training_data=True, rollout_id=rollout_id,
                checkpoint_id=identity['policy_checkpoint'], served_model_alias=identity['actor_alias'],
                summary_model_alias=MODEL, policy_version=identity['policy_version'],
                summary_checkpoint_id=identity['base_checkpoint_sha256'])
        require(actor_gate(identity) is True, 'Actor epoch changed during the episode')
        patch = runner.collect_patch(workspace)
        (run_dir / 'agent.patch').write_text(patch)
        verification = runner.verify(task, patch, run_dir)
    require(verification.get('failure_stage') in (None, 'pytest', 'agent_patch_apply'),
            'Infrastructure/verifier setup failure is not a training reward')
    if verification.get('failure_stage') == 'pytest':
        require(verification.get('pytest_exit_code') == 1, 'Pytest interruption/internal error is not a training reward')
    require(type(verification.get('resolved')) is bool, 'Actual binary grader result required')
    calls = [json.loads(line) for line in (run_dir / 'training_calls.jsonl').read_text().splitlines()]
    segments, counts = segments_from_calls(calls, identity=identity, rollout_id=rollout_id)
    density_path = run_dir / 'density-calls.json'
    density = json.loads(density_path.read_text())
    require(len(density) == len(segments), 'Every actual acting call needs an independently retained sampler witness')
    trajectory = json.loads((run_dir / 'trajectory.json').read_text())
    messages = trajectory.get('messages', [])
    tool_attempt = (any(message.get('extra', {}).get('actions') for message in messages)
                    and any(message.get('role') == 'tool' for message in messages))
    require(tool_attempt, 'At least one actual tool attempt is required')
    reset_path = run_dir / 'environment-reset.json'
    reset_path.write_text(json.dumps({'base_commit': head.stdout.strip(), 'snapshot_sha256': identity['snapshot_sha256'],
                                     'environment_reset_id': str(run_dir.resolve())}, indent=2)+'\n')
    verification_path = run_dir / 'grader-result.json'
    verification_path.write_text(json.dumps(verification, indent=2)+'\n')
    links = {str(path.resolve()): sha(path) for path in (
        RUNNER, Path(__file__), PARTITION, snapshot, density_path, run_dir / 'training_calls.jsonl',
        run_dir / 'trajectory.json', run_dir / 'agent.patch', reset_path, verification_path)}
    for call in density:
        for path, digest in call['direct_source_sha256'].items():
            require(path not in links or links[path] == digest, 'Conflicting original capture source links')
            require(sha(path) == digest, 'Actual capture source changed')
            links[path] = digest
    record = {'task_id': task_id, 'rollout_id': rollout_id, 'cycle_id': cycle_id,
        'attempt_index': attempt_index, 'seed': seed, 'actor_identity': identity,
        'policy_version': identity['policy_version'], 'policy_base': MODEL, 'policy_precision': 'bf16',
        'policy_checkpoint': identity['policy_checkpoint'], 'base_checkpoint_sha256': identity['base_checkpoint_sha256'],
        'environment_reset_id': str(run_dir.resolve()), 'reset_observed': True,
        'snapshot_sha256': identity['snapshot_sha256'], 'tool_attempt': True,
        'reward': float(verification['resolved']), 'reward_source': 'grader:' + runner.GRADER_VERSION,
        'segments': segments, 'request_token_counts': counts, 'density_calls': density,
        'episode': episode, 'verification': verification, 'complete_episode_seconds': time.monotonic()-started,
        'diagnostic_limits': {'max_output_tokens': 512, 'max_steps': 2, 'tool_seconds': 30},
        'quality_qualification': False, 'balanced_32k_boundary_qualified': False,
        'direct_source_sha256': links}
    with (run_dir / 'e2b-episode.json').open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return record
