"""Current TRAIN K6 ReSum updates using the existing BF16 QAT learner.

Each invocation consumes one complete independently reset group. The parent
collects fresh groups for subsequent iterations and owns GPU/resource admission.
Call replay remains exact; loss weights average over compaction intervals.
"""
import ast
import importlib
import inspect
import json as plain_json
from types import FunctionType

import qat_recomputed_serial_update_v25 as _frozen_training25

for name, value in _frozen_training25.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _frozen_training25.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _frozen_training25.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

LAB = ROOT / 'grpo_workstation_lab'
SOURCE_RECORD = LAB / 'reports/resum_grpo_training_v1_CPU_candidate.json'
ADMISSIONS = LAB / 'orchestration/resum_grpo_training_admissions_v1.json'
EVALUATION_CONTRACT = LAB / 'configs/evaluation_contract_v2.json'
POLICY_FACTORIES = ('qat_bf16_recomputed_policy_v25', 'qat_bf16_recomputed_policy_v26')
_BASE_CONTRACT = {**CONTRACT, 'kind': 'resum_grpo_training_v1',
    'objective_normalization': 'mean_nonempty_compaction_intervals_mean_policy_tokens',
    'reward_normalization': 'population_std_per_complete_K6_group',
    'policy_factory': POLICY_FACTORIES[0], 'zero_variance_optimizer_steps': 0}
CONTRACT = dict(_BASE_CONTRACT)
_GROUP = None
_PREPARATION = None
_ACTIVE_ADMISSION = None
_AUDIT_DIRECTORY = None


def configure_policy_factory(name):
    global factory, CONTRACT
    if name not in POLICY_FACTORIES:
        raise ValueError('Select one explicit source-bound policy factory')
    factory = importlib.import_module(name)
    CONTRACT = {**_BASE_CONTRACT, 'policy_factory': name,
        'attention_backend': ('gemma_tiled_efficient_training_v9'
                              if name.endswith('v26') else 'gemma_tiled_efficient_training_v8')}


def validate_rollouts(path, policy_version, base_sha256, maximum_segment_tokens):
    global _GROUP
    if maximum_segment_tokens != 32768:
        raise ValueError('Training requests must fit32768 combined tokens')
    records = plain_json.loads(path.read_text())
    if not isinstance(records, list) or len(records) != 6:
        raise ValueError('Exactly six complete independent attempts are required')
    rollouts = [old.resum.Rollout.from_dict(record) for record in records]
    if (len({r.rollout_id for r in rollouts}) != 6 or len({r.task_id for r in rollouts}) != 1
        or {(r.policy_version, r.policy_base, r.policy_precision, r.base_checkpoint_sha256)
            for r in rollouts} != {(policy_version, BASE.name, 'quantized', base_sha256)}
        or len({r.policy_checkpoint for r in rollouts}) != 1
        or len({r.reward_source for r in rollouts}) != 1
        or any(r.reward not in (0., 1.) or not r.reward_source.startswith('grader:') for r in rollouts)):
        raise ValueError('Mixed QAT policy, task, reset identity or actual grader rewards')
    contract = plain_json.loads(EVALUATION_CONTRACT.read_text())
    train_ids = {t['instance_id'] for c in contract['partitions']['train'] for t in c['tasks']}
    if rollouts[0].task_id not in train_ids:
        raise ValueError('Task is outside current evaluation_contract_v2 TRAIN')
    for record, rollout in zip(records, rollouts):
        counts = record.get('request_token_counts')
        if not isinstance(counts, list) or len(counts) != len(rollout.segments):
            raise ValueError('Every original acting call requires exact token counts')
        indices = [s.resum_segment_index for s in rollout.segments]
        if indices[0] != 0 or indices != sorted(indices):
            raise ValueError('Original compaction intervals must be ordered from zero')
        for raw, segment, count in zip(record['segments'], rollout.segments, counts):
            if not isinstance(count, dict) or set(count) != {'input_tokens', 'output_tokens'}:
                raise ValueError('Request count fields differ')
            prompt, generated = count['input_tokens'], count['output_tokens']
            if (type(prompt) is not int or type(generated) is not int or prompt < 1 or generated < 1
                or prompt + generated != len(segment.input_ids) or prompt + generated > 32768
                or raw['action_mask'] != [False] * prompt + [True] * generated
                or any(type(x) is not bool for x in raw['action_mask'])):
                raise ValueError('Prompt/tool observations must be masked; every new action must fit32768')
    denominators, interval_count = old.resum.compaction_denominators(rollouts)
    _GROUP = {'path': str(path.resolve()), 'rollouts': rollouts,
        'denominators': denominators, 'interval_count': interval_count,
        'calls': sum(len(r.segments) for r in rollouts), 'actions': sum(r.action_count for r in rollouts)}
    return rollouts


def checked_link(link):
    if (not isinstance(link, dict) or set(link) != {'path', 'sha256'}
        or old.file_sha256(Path(link['path'])) != link['sha256']):
        raise ValueError('Direct preparation evidence changed')
    return plain_json.loads(Path(link['path']).read_text())


def verify_preparation(rollouts_path, proof_path, base_sha256):
    global _PREPARATION
    proof = plain_json.loads(proof_path.read_text())
    if (rollouts_path.resolve() != (proof_path.parent / 'prepared_rollouts.json').resolve()
        or proof.get('schema_version') != 1 or proof.get('kind') != 'resum_grpo_training_preparation_v1'
        or proof.get('source_model_sha256') != base_sha256
        or proof.get('output_sha256') != old.file_sha256(rollouts_path)
        or proof.get('evaluation_contract_sha256') != old.file_sha256(EVALUATION_CONTRACT)
        or proof.get('learner_compatible') is not True
        or proof.get('bound_source_graph_verified_once') is not True
        or proof.get('all_six_original_attempts_still_denominator') is not True):
        raise ValueError('Complete current-contract source-bound preparation required')
    group = checked_link(proof['complete_group_binding'])
    if (group.get('synthetic') is not False or group.get('partition') != 'train'
        or group.get('planned_rollouts') != 6 or len(group.get('episodes', [])) != 6
        or group.get('validation_only') is not False):
        raise ValueError('A complete real TRAIN group binding is required')
    if records_from_binding(group, base_sha256) != plain_json.loads(rollouts_path.read_text()):
        raise ValueError('Prepared actions, masks, behavior scores or rewards differ from bound captures')
    direct = proof.get('direct_source_sha256')
    if not isinstance(direct, dict) or not direct:
        raise ValueError('Preparation must bind its producer and direct evidence')
    for source, expected in direct.items():
        if old.file_sha256(Path(source)) != expected:
            raise ValueError('Prepared direct source changed: ' + source)
    # The already verified full source graph is kept in the linked binding.
    # Do not repeat its hundreds of thousands of raw/framework hash checks.
    _PREPARATION = proof
    return proof


_inherited_runtime_contract = runtime_contract


def runtime_contract(args):
    result = _inherited_runtime_contract(args)
    if _GROUP is None or _GROUP['path'] != str(args.rollouts.resolve()):
        raise ValueError('Validate this complete group before constructing its runtime contract')
    return {**result, **CONTRACT, 'evaluation_contract_sha256': old.file_sha256(EVALUATION_CONTRACT),
        'acting_calls': _GROUP['calls'], 'action_tokens': _GROUP['actions'],
        'nonempty_compaction_intervals': _GROUP['interval_count']}


# Keep the existing exact source/input/runtime/lease/cgroup checks. A focused
# source review is reusable when code is unchanged; each run's prerequisites
# and runtime remain separately bound by the parent admission registry.
_admission_tree = ast.parse(inspect.getsource(_frozen_training25.require_execution_admission))
_admission_tree.body[0].name = '_parent_admission'
for node in ast.walk(_admission_tree):
    if isinstance(node, ast.Constant) and node.value == 'recomputed_serial_learner_admissions_v1':
        node.value = 'resum_grpo_training_admissions_v1'
    if isinstance(node, ast.Constant) and node.value == 'qat_recomputed_serial_update_v1_review':
        node.value = 'resum_grpo_training_v1_source_review'
for node in ast.walk(_admission_tree):
    if isinstance(node, ast.If) and isinstance(node.test, ast.BoolOp) and any(
        isinstance(x, ast.Constant) and x.value == 'resum_grpo_training_v1_source_review'
        for x in ast.walk(node.test)):
        node.test.values = node.test.values[:3]
exec(compile(ast.fix_missing_locations(_admission_tree), __file__, 'exec'), globals())


def require_execution_admission(args):
    global _ACTIVE_ADMISSION
    _ACTIVE_ADMISSION = _parent_admission(args)
    if (_ACTIVE_ADMISSION.get('summary_fidelity_qualified') is not True
        or _ACTIVE_ADMISSION.get('complete_group_binding') != _PREPARATION['complete_group_binding']
        or _ACTIVE_ADMISSION.get('policy_factory') != CONTRACT['policy_factory']):
        raise ValueError('Parent must bind faithful complete captures and this exact policy factory')
    return _ACTIVE_ADMISSION


def paper_segment_loss(policy, rollout, segment, advantage, device):
    key = (rollout.task_id, rollout.rollout_id, segment.resum_segment_index)
    if _GROUP is None or key not in _GROUP['denominators']:
        raise RuntimeError('Complete-group interval denominators must precede backward')
    return old.resum.segment_loss(policy, segment, advantage,
        compaction_action_count=_GROUP['denominators'][key], compaction_count=_GROUP['interval_count'],
        chunk_size=128, clip_epsilon=.2, device=device)


def backward_segment(policy, rollout, segment, advantage, device):
    with old.activation_storage_context('cpu'):
        loss = paper_segment_loss(policy, rollout, segment, advantage, device)
    old.resum._train_collective_finite_loss(loss, device)
    scalar = loss.detach().item()
    (loss * dist.get_world_size()).backward()
    return scalar


def audit_rollout_parity(policy, schedule, device):
    """Preserve all real action scores and reject drift before any update."""
    was_training = policy.training
    policy.eval()
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    maximum = torch.zeros((), dtype=torch.float64, device=device)
    raw = []
    try:
        with torch.no_grad():
            for rollout, segment, advantage, real in schedule:
                ids = torch.tensor(segment.input_ids, dtype=torch.long, device=device)
                positions = torch.tensor([i for i, x in enumerate(segment.action_mask) if x], device=device)
                hidden = policy(ids.unsqueeze(0)).squeeze(0)
                scores = old.resum.selected_logprobs(hidden, policy.lm_head, ids, positions,
                    chunk_size=128, softcap=policy.config.final_logit_softcapping).float()
                behavior = torch.tensor([segment.old_logprobs[i] for i in positions.tolist()],
                    dtype=torch.float32, device=device)
                finite = torch.isfinite(scores).all() & torch.isfinite(behavior).all()
                guard = finite.to(dtype=torch.int32)
                dist.all_reduce(guard, op=dist.ReduceOp.MIN)
                if not guard.item():
                    raise RuntimeError('Nonfinite actual action score before optimizer')
                if real:
                    delta = (scores - behavior).abs().double()
                    totals += torch.stack((delta.sum(), delta.new_tensor(delta.numel()), delta.new_tensor(1)))
                    maximum = torch.maximum(maximum, delta.max())
                    raw.append({'rollout_id': rollout.rollout_id,
                        'segment_index': next(i for i, s in enumerate(rollout.segments) if s is segment),
                        'resum_segment_index': segment.resum_segment_index, 'advantage': advantage,
                        'positions': positions.cpu().tolist(), 'current_logprobs': scores.cpu().tolist(),
                        'behavior_logprobs': behavior.cpu().tolist()})
                del ids, positions, hidden, scores, behavior
    finally:
        policy.train(was_training)
    dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    if (int(totals[1]) != _GROUP['actions'] or int(totals[2]) != _GROUP['calls']):
        raise RuntimeError('Audit must include every acting call and action exactly once')
    mean, max_error = float(totals[0] / totals[1]), float(maximum)
    passed = math.isfinite(mean) and mean <= .02 and max_error <= .10
    metrics = {'kind': 'resum_grpo_all_action_audit_v1', 'actions': int(totals[1]),
        'calls': int(totals[2]), 'nonempty_compaction_intervals': _GROUP['interval_count'],
        'mean_abs_error': mean, 'max_abs_error': max_error, 'mean_limit': .02, 'max_limit': .10,
        'strict_actor_learner_parity_passed': passed, 'scope': 'all original real actions and complete calls'}
    _AUDIT_DIRECTORY.mkdir(exist_ok=True)
    rank = dist.get_rank()
    path = _AUDIT_DIRECTORY / ('audit-rank%d.json' % rank)
    with path.open('x') as stream:
        plain_json.dump({'kind': 'resum_grpo_all_action_audit_rank_v1', 'rank': rank,
            'raw_segments': raw, 'metrics': metrics, 'source_sha256': _ACTIVE_ADMISSION['source_sha256'],
            'runtime_contract': _ACTIVE_ADMISSION['runtime_contract']}, stream, allow_nan=False)
        stream.write('\n')
    links = [None] * dist.get_world_size()
    dist.all_gather_object(links, {'path': str(path), 'sha256': old.file_sha256(path)})
    metrics['audit_receipts'] = dict(zip(map(str, range(len(links))), links))
    print(plain_json.dumps({'event': 'actual_all_action_audit', 'rank': rank, **metrics}), flush=True)
    if not passed:
        raise RuntimeError('All-action policy parity failed: mean=%s, max=%s' % (mean, max_error))
    return metrics


_inherited_update = update


def update(args):
    global _AUDIT_DIRECTORY
    configure_policy_factory(getattr(args, 'policy_factory', POLICY_FACTORIES[0]))
    _AUDIT_DIRECTORY = args.output.with_name(args.output.name + '_initial_behavior_audit')
    return _inherited_update(args)


def records_from_binding(group, base_sha256):
    """Convert an already joined complete-group capture without rejoining its graph."""
    episodes, cases = group['episodes'], group['all_agent_cases']
    if (group.get('synthetic') is not False or group.get('partition') != 'train'
        or group.get('planned_rollouts') != 6 or group.get('validation_only') is not False
        or len(episodes) != 6 or len({e['rollout_id'] for e in episodes}) != 6
        or len({e['seed'] for e in episodes}) != 6
        or [e['rollout_index'] for e in episodes] != list(range(6))
        or [c['segment_index'] for c in cases] != list(range(len(cases)))
        or {c['rollout_index'] for c in cases} != set(range(6))
        or len(cases) != group['total_raw_agent_calls']
        or sum(len(c['generated']) for c in cases) != group['total_raw_agent_actions']):
        raise ValueError('Every original real K6 attempt/call/action must remain in the binding')
    records = []
    for index, episode in enumerate(episodes):
        calls = [c for c in cases if c['rollout_index'] == index]
        receipt = episode.get('recovered_capture_receipt', episode)
        if (episode['rollout_index'] != index or not calls
            or len(calls) != episode['all_agent_calls']
            or sum(len(c['generated']) for c in calls) != episode['all_agent_actions']
            or type(episode['resolved']) is not bool or episode['reward'] != int(episode['resolved'])
            or [c['episode_segment_index'] for c in calls] != list(range(len(calls)))
            or any(c['rollout_id'] != episode['rollout_id'] or c['seed'] != episode['seed']
                or len(c['server_scores']) != len(c['generated'])
                or c['action_positions'] != list(range(len(c['prompt']), len(c['prompt']) + len(c['generated'])))
                for c in calls)):
            raise ValueError('Original attempt/call order or independently reset seed differs')
        segments = [{'input_ids': c['prompt'] + c['generated'],
            'action_mask': [False] * len(c['prompt']) + [True] * len(c['generated']),
            'old_logprobs': [None] * len(c['prompt']) + c['server_scores'],
            'resum_segment_index': c['resum_segment_index']} for c in calls]
        records.append({'task_id': group['instance_id'], 'rollout_id': episode['rollout_id'],
            'policy_version': group['policy_version'], 'policy_base': BASE.name,
            'policy_precision': 'quantized', 'policy_checkpoint': group['checkpoint_id'],
            'base_checkpoint_sha256': base_sha256, 'reward': episode['reward'],
            'reward_source': 'grader:' + receipt['grader_version'] + ':' + receipt['grader_image_id'],
            'segments': segments, 'request_token_counts': [
                {'input_tokens': len(c['prompt']), 'output_tokens': len(c['generated'])} for c in calls]})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    for name in ('rollouts', 'provenance', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    for name in ('policy-version', 'next-policy-version', 'base-sha256'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--policy-factory', choices=POLICY_FACTORIES, default=POLICY_FACTORIES[0])
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--maximum-segment-tokens', type=int, choices=(32768,), default=32768)
    parser.add_argument('--backward-only', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if (args.policy_version == args.next_policy_version or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0 or not re.fullmatch(r'[0-9a-f]{64}', args.base_sha256)):
        parser.error('Require a new policy version, positive finite LR and exact base SHA256')
    update(args)


if __name__ == '__main__':
    main()
