"""One fresh K6 step with native policy values and a disclosed custom LoRA VJP.

Behavior scores remain captured sampler values. Current values must be separately
recomputed native scores from every exact teacher-forced call. This is a gradient
surrogate transfer; it does not qualify the failed custom forward as the actor.
"""
import ast
import inspect
from types import FunctionType

import resum_grpo_training_v1 as _native_source_v1
import fresh_grounded_K6_common_v1 as capture
import native_current_density_probe_v1 as native

for name, value in _native_source_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _native_source_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _native_source_v1.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

SOURCE_RECORD = LAB / 'reports/resum_grpo_training_native_value_v1_CPU_candidate.json'
ADMISSIONS = LAB / 'orchestration/resum_grpo_training_native_value_admissions_v1.json'
_BASE_CONTRACT = {**_BASE_CONTRACT, 'kind': 'resum_grpo_training_native_value_v1',
    'policy_value_source': 'independently_recomputed_native_current_all_action_scores',
    'policy_gradient': 'explicit_custom_learner_selected_logprob_VJP_surrogate',
    'native_exact_backward_claim': False, 'custom_forward_actor_parity_claim': False,
    'steps_per_fresh_complete_group': 1, 'same_group_reuse': False}
CONTRACT = dict(_BASE_CONTRACT)
_NATIVE_VALUES = None
_ADAPTER_BEFORE = None
_ACCUMULATED = set()
_OPTIMIZER_STEPS = 0
_v1_update = update
_v1_require_admission = require_execution_admission
_v1_runtime_contract = runtime_contract


def call_key(rollout, segment):
    matches = [index for index, value in enumerate(rollout.segments) if value is segment]
    return (rollout.rollout_id, matches[0]) if len(matches) == 1 else None


def verify_native_values(path):
    """Read independently recomputed values from raw transport, not saved score arrays."""
    global _NATIVE_VALUES
    proof = plain_json.loads(path.read_text())
    group_link = _PREPARATION['complete_group_binding']
    group = checked_link(group_link)
    if (proof.get('schema_version') != 1 or proof.get('kind') != 'resum_native_current_action_values_v1'
        or proof.get('status') != 'complete' or proof.get('complete_group_binding') != group_link
        or proof.get('prepared_rollouts_sha256') != old.file_sha256(Path(_GROUP['path']))
        or proof.get('base_checkpoint_sha256') != _PREPARATION['source_model_sha256']
        or proof.get('policy_version') != group['policy_version']
        or proof.get('policy_checkpoint') != group['checkpoint_id']
        or proof.get('current_density_independently_recomputed') is not True
        or proof.get('original_behavior_scores_replaced') is not False
        or proof.get('optimizer_steps_during_native_collection') != 0):
        raise ValueError('Complete independent current native density proof required')
    binding = capture.validate_binding(proof['binding'])
    if (binding['policy'] != {'version': group['policy_version'],
        'alias': proof['binding']['policy']['alias'], 'checkpoint': group['checkpoint_id']}
        or len(proof.get('cases', [])) != len(group['all_agent_cases'])):
        raise ValueError('Native values must select the exact captured current policy and all calls')
    serving = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/completion/serving.py'
    if (old.file_sha256(serving) != proof['source_sha256'].get(str(serving.relative_to(ROOT)))
        or serving.read_text().count('request_id_item = f"{request_id}-{i}"') != 1):
        raise ValueError('Exact completion prompt-index0 native mapping changed')
    values, request_ids = {}, set()
    alias = binding['policy']['alias']
    request_body = FunctionType(native.request_body.__code__, {**native.__dict__, 'MODEL': alias})
    parse = FunctionType(native.parse_response.__code__, {**native.__dict__, 'MODEL': alias})
    for case, item in zip(group['all_agent_cases'], proof['cases']):
        key = (case['rollout_id'], case['episode_segment_index'])
        if key in values or item['rollout_id'] != key[0] or item['episode_segment_index'] != key[1]:
            raise ValueError('Native action call missing, reordered, duplicated or substituted')
        if item.get('density_mode') == 'native_autoregressive_forced_decode':
            from native_autoregressive_trace_verify_v1 import verify_call
            # This verifier reads independent current logits before forcing,
            # exact committed native tokens, and all-three-PP identity receipts.
            if binding['policy']['version'] != 'base':
                raise ValueError('Updated-policy forced replay requires an admitted adapter-byte witness')
            verified = verify_call(binding, case, item['actual_HTTP'])
            if (verified['response_id'] in request_ids
                or verified['forced_sampling_logprobs_used_as_current'] is not False
                or verified['original_behavior_scores_replaced'] is not False
                or verified['action_positions'] != case['action_positions']
                or len(verified['current_native_logprobs']) != len(case['generated'])):
                raise ValueError('Every original action needs independent raw CURRENT native density')
            request_ids.add(verified['response_id'])
            values[key] = verified['current_native_logprobs']
            continue
        if item.get('density_mode', 'native_completion_prompt_logprobs') != 'native_completion_prompt_logprobs':
            raise ValueError('Unproved native current density mode')
        http = checked_link(item['actual_HTTP'])
        if (http.get('http_status') != 200 or http.get('endpoint') != binding['acting']['base_url'] + '/completions'
            or hashlib.sha256(http['request_body_utf8'].encode()).hexdigest() != http['request_body_sha256']
            or hashlib.sha256(http['response_body_utf8'].encode()).hexdigest() != http['response_body_sha256']):
            raise ValueError('Independent native raw HTTP transport changed')
        body = plain_json.loads(http['request_body_utf8'])
        response = plain_json.loads(http['response_body_utf8'])
        if body != request_body(case) or response['id'] in request_ids:
            raise ValueError('Exact independently teacher-forced native request required')
        request_ids.add(response['id'])
        parsed = parse(case, body, response)
        # Installed completion serving appends prompt index0 to the engine ID.
        # Only a private one-token sampler view changes; durable bytes stay raw.
        private = {**parsed['generated_only_binding_response'], 'id': response['id'] + '-0'}
        capture.native_join(binding, parsed['generated_only_binding_request'], private)
        values[key] = parsed['current_native_prompt_logprobs']
    if sum(len(value) for value in values.values()) != _GROUP['actions']:
        raise ValueError('Every original real action requires independently recomputed native density')
    _NATIVE_VALUES = values
    return proof


def native_surrogate_value(current, surrogate):
    if current.requires_grad or current.shape != surrogate.shape:
        raise ValueError('Native values must be detached and match the selected surrogate actions')
    if not torch.isfinite(current).all() or not torch.isfinite(surrogate).all():
        raise ValueError('Native policy values and custom derivative surrogate must be finite')
    # Subtract first so the forward value remains exactly native in FP32.
    return current + (surrogate - surrogate.detach())


def native_score_tensor(rollout, segment, device):
    key = call_key(rollout, segment)
    if _NATIVE_VALUES is None or key not in _NATIVE_VALUES:
        raise ValueError('Independent all-action native values must precede audit and backward')
    return torch.tensor(_NATIVE_VALUES[key], dtype=torch.float32, device=device)


def paper_segment_loss(policy, rollout, segment, advantage, device):
    key = (rollout.task_id, rollout.rollout_id, segment.resum_segment_index)
    if _GROUP is None or key not in _GROUP['denominators']:
        raise ValueError('Complete-group compaction interval denominators required')
    ids = torch.tensor(segment.input_ids, dtype=torch.long, device=device)
    positions = torch.tensor([i for i, active in enumerate(segment.action_mask) if active], device=device)
    behavior = torch.tensor([segment.old_logprobs[i] for i in positions.tolist()], dtype=torch.float32, device=device)
    hidden = policy(ids.unsqueeze(0)).squeeze(0)
    surrogate = old.resum.selected_logprobs(hidden, policy.lm_head, ids, positions,
        chunk_size=128, softcap=policy.config.final_logit_softcapping)
    if call_key(rollout, segment) is None:  # Existing non-real distributed padding.
        if advantage != 0:
            raise ValueError('Only zero-advantage non-real padding may omit native values')
        return surrogate.sum() * 0
    current = native_surrogate_value(native_score_tensor(rollout, segment, device), surrogate)
    return old.resum.clipped_grpo_loss(current, behavior, advantage, clip_epsilon=.2) / (
        _GROUP['denominators'][key] * _GROUP['interval_count'])


def backward_segment(policy, rollout, segment, advantage, device):
    with old.activation_storage_context('cpu'):
        loss = paper_segment_loss(policy, rollout, segment, advantage, device)
    old.resum._train_collective_finite_loss(loss, device)
    scalar = loss.detach().item()
    (loss * dist.get_world_size()).backward()
    key = call_key(rollout, segment)
    if key is not None:
        if key in _ACCUMULATED:
            raise RuntimeError('A real call cannot be accumulated twice in this one-step group')
        _ACCUMULATED.add(key)
    return scalar


def guarded_optimizer_step(policy, optimizer):
    global _OPTIMIZER_STEPS
    keys = [None] * dist.get_world_size()
    dist.all_gather_object(keys, sorted(_ACCUMULATED))
    flat = [key for rank_keys in keys for key in rank_keys]
    if (_OPTIMIZER_STEPS != 0 or len(flat) != len(set(flat)) or set(flat) != set(_NATIVE_VALUES)
        or _ADAPTER_BEFORE is None or adapter_checksum(old.resum.adapter_state(policy)) != _ADAPTER_BEFORE):
        raise RuntimeError('Exactly one complete-group step requires the unchanged current adapter')
    optimizer.step()
    _OPTIMIZER_STEPS = 1


# Keep the exact complete-group strict audit, replacing its policy-value source.
_audit_tree = ast.parse(inspect.getsource(_native_source_v1.audit_rollout_parity))
_audit_tree.body[0].name = '_native_audit_impl'
_removed = _replaced = 0
class NativeAudit(ast.NodeTransformer):
    def visit_Assign(self, node):
        global _removed, _replaced
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == 'hidden':
                _removed += 1
                return None
            if node.targets[0].id == 'scores':
                _replaced += 1
                node.value = ast.parse('native_score_tensor(rollout, segment, device) if real else '
                    'torch.zeros(len(positions), dtype=torch.float32, device=device)', mode='eval').body
        return self.generic_visit(node)
    def visit_Constant(self, node):
        if node.value == 'resum_grpo_all_action_audit_v1':
            node.value = 'resum_grpo_native_current_all_action_audit_v1'
        if node.value == 'resum_grpo_all_action_audit_rank_v1':
            node.value = 'resum_grpo_native_current_all_action_audit_rank_v1'
        if node.value == 'strict_actor_learner_parity_passed':
            node.value = 'strict_native_current_behavior_parity_passed'
        if node.value == 'all original real actions and complete calls':
            node.value = 'independent native CURRENT values for all original real actions and complete calls; custom derivative surrogate disclosed'
        return node
    def visit_Delete(self, node):
        node.targets = [target for target in node.targets if not isinstance(target, ast.Name) or target.id != 'hidden']
        return node
_audit_tree = NativeAudit().visit(_audit_tree)
if (_removed, _replaced) != (1, 1):
    raise ValueError('Pinned all-action audit shape changed')
exec(compile(ast.fix_missing_locations(_audit_tree), __file__, 'exec'), globals())


def audit_rollout_parity(policy, schedule, device):
    global _ADAPTER_BEFORE
    state = old.resum.adapter_state(policy)
    _ADAPTER_BEFORE = adapter_checksum(state)
    if _ACTIVE_ADMISSION['runtime_contract']['policy_version'] == 'base':
        b = [value for name, value in state.items() if 'lora_B' in name]
        if not b or any(torch.count_nonzero(value).item() for value in b):
            raise RuntimeError('Initial current base learner requires every LoRA B exactly zero')
    elif _ADAPTER_BEFORE != _PREPARATION_NATIVE['policy_checkpoint']:
        raise RuntimeError('Learner adapter bytes differ from the native current actor checkpoint')
    return _native_audit_impl(policy, schedule, device)


# The core has one optimizer step after all gradient accumulation. Preserve the
# surrounding exporter, checkpoint history and six-rank RNG/AdamW machinery.
_step_tree = ast.parse(inspect.getsource(_native_source_v1._update))
_step_tree.body[0].name = '_update'
_step_calls = 0
for node in ast.walk(_step_tree):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name) and node.func.value.id == 'optimizer' and node.func.attr == 'step'):
        _step_calls += 1
        node.func = ast.Name(id='guarded_optimizer_step', ctx=ast.Load())
        node.args = [ast.Name(id='policy', ctx=ast.Load()), ast.Name(id='optimizer', ctx=ast.Load())]
if _step_calls != 1:
    raise ValueError('Pinned one-step update shape changed')
exec(compile(ast.fix_missing_locations(_step_tree), __file__, 'exec'), globals())

def _admission_literal(value):
    if isinstance(value, frozenset):
        return frozenset(_admission_literal(item) for item in value)
    if isinstance(value, str):
        return {'resum_grpo_training_admissions_v1': 'resum_grpo_training_native_value_admissions_v1',
            'resum_grpo_training_v1_source_review': 'resum_grpo_training_native_value_v1_source_review',
            'natural_policy_parity': 'native_current_values'}.get(value, value)
    return value
_parent_admission = FunctionType(_parent_admission.__code__.replace(co_consts=tuple(
    _admission_literal(value) for value in _parent_admission.__code__.co_consts)), globals())


def runtime_contract(args):
    return {**_v1_runtime_contract(args), 'native_current_values_sha256': old.file_sha256(args.native_current_values),
        'native_current_values_path': str(args.native_current_values.resolve())}


def require_execution_admission(args):
    global _PREPARATION_NATIVE
    _PREPARATION_NATIVE = verify_native_values(args.native_current_values)
    return _v1_require_admission(args)


def update(args):
    global _NATIVE_VALUES, _ADAPTER_BEFORE, _ACCUMULATED, _OPTIMIZER_STEPS
    _NATIVE_VALUES, _ADAPTER_BEFORE = None, None
    _ACCUMULATED, _OPTIMIZER_STEPS = set(), 0
    return _v1_update(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    for name in ('rollouts', 'provenance', 'output', 'native-current-values'):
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
