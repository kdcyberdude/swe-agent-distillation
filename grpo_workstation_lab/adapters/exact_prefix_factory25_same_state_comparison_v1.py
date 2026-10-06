"""Effective frozen V4 baseline versus prefix, with zero optimizer steps."""
import ast
import inspect
import math
from pathlib import Path
import time

import exact_prefix_factory25_zero_step_benchmark_v1 as _comparison_template_v1
import exact_prefix_factory25_zero_step_benchmark_v3 as prefix

prepare = prefix.prepare
factory25_scope = prefix.factory25_scope
planner = prefix.planner
require_replicated_head = prefix.require_replicated_head
_changes = {'schedule': 0, 'loop': 0, 'iteration': 0, 'real_forwards': 0}


def effective_schedule(rollouts, advantages, rank):
    import resum_grpo_training_native_value_v4 as learner
    if learner._update.__globals__ is not learner.__dict__ or (
        learner._update.__globals__['serialized_segment_schedule'] is not learner.serialized_segment_schedule
        or learner._update.__globals__['backward_segment'] is not learner.backward_segment):
        raise ValueError('Baseline must use the effective frozen V4 update schedule and backward')
    return learner._update.__globals__['serialized_segment_schedule'](
        rollouts, advantages, rank=rank, world_size=6)


class EffectiveBaseline(ast.NodeTransformer):
    def visit_Assign(self, node):
        if ast.unparse(node) == 'schedule = chain_schedule(plan, rank)':
            _changes['schedule'] += 1
            return ast.parse("schedule = effective_schedule(inputs['rollouts'], inputs['advantages'], rank)").body[0]
        return self.generic_visit(node)

    def visit_For(self, node):
        if ast.unparse(node.target) == 'chain' and ast.unparse(node.iter) == 'schedule':
            _changes['loop'] += 1
            return ast.parse('for rollout, segment, advantage, real in schedule:\n'
                '    losses.append(learner.backward_segment(policy, rollout, segment, advantage, device))').body[0]
        return self.generic_visit(node)

    def visit_Dict(self, node):
        node = self.generic_visit(node)
        for index, (key, value) in enumerate(zip(node.keys, node.values)):
            if isinstance(key, ast.Constant) and key.value == 'group_iteration':
                if not isinstance(value, ast.Constant) or value.value != 2:
                    raise ValueError('Pinned original API campaign counter changed')
                _changes['iteration'] += 1
                node.values[index] = ast.parse("inputs['group_iteration']", mode='eval').body
            if isinstance(key, ast.Constant) and key.value == 'real_chain_forwards':
                _changes['real_forwards'] += 1
                key.value = 'real_call_forwards'
                node.values[index] = ast.parse('sum(real for _, _, _, real in schedule)', mode='eval').body
        return node


_tree = ast.parse(inspect.getsource(_comparison_template_v1.run))
_tree.body[0].name = '_baseline_run'
exec(compile(ast.fix_missing_locations(EffectiveBaseline().visit(_tree)), __file__, 'exec'), globals())
if _changes != {'schedule': 1, 'loop': 1, 'iteration': 1, 'real_forwards': 1}:
    raise ValueError('Pinned baseline API structure changed')


def expected_losses(inputs, rank, branch, device):
    """Original native terms; preserve the actual branch's FP32 addition order."""
    import torch
    import resum_grpo_training_native_value_v4 as learner
    terms = {}
    for chain in inputs['plan']['chains']:
        for call in chain['call_slices']:
            native = torch.tensor(call['current_native_logprobs'], dtype=torch.float32, device=device)
            behavior = torch.tensor(call['old_logprobs'], dtype=torch.float32, device=device)
            terms[(chain['rollout_id'], call['episode_segment_index'])] = learner.old.resum.clipped_grpo_loss(
                native, behavior, call['advantage'], clip_epsilon=.2) / (
                call['compaction_action_count'] * call['compaction_count'])
    if set(terms) != set(learner._NATIVE_VALUES):
        raise ValueError('Every original native loss term required')
    if branch == 'baseline':
        return [terms[learner.call_key(rollout, segment)].item() if real else 0.
            for rollout, segment, _, real in effective_schedule(inputs['rollouts'], inputs['advantages'], rank)]
    if branch != 'prefix':
        raise ValueError('Only the two prespecified comparison branches are allowed')
    losses = []
    for chain in prefix.chain_schedule(inputs['plan'], rank):
        loss = None
        if chain is not None:
            for call in chain['call_slices']:
                term = terms[(chain['rollout_id'], call['episode_segment_index'])]
                loss = term if loss is None else loss + term
        losses.append(0. if loss is None else loss.item())
    return losses


def run_branch(policy, optimizer, inputs, device, audit_directory, source_pins, branch):
    import resum_grpo_training_native_value_v4 as learner
    if type(inputs.get('group_iteration')) is not int or not 2 <= inputs['group_iteration'] <= 6:
        raise ValueError('Actual prespecified campaign iteration2..6 required')
    with factory25_scope():
        if branch == 'baseline':
            result = _baseline_run(policy, optimizer, inputs, device, audit_directory, source_pins)
        elif branch == 'prefix':
            result = prefix.run(policy, optimizer, inputs, device, audit_directory, source_pins)
        else:
            raise ValueError('Only baseline then prefix are permitted')
    if result['losses'] != expected_losses(inputs, result['rank'], branch, device):
        raise RuntimeError('Observed losses differ from exact original native objective terms')
    schedule = learner._update.__globals__['serialized_segment_schedule']
    return {**result, 'branch': branch, 'original_native_objective_loss_exact': True,
        'loss_comparison': 'Exact original native terms; exact branch FP32 sum order; no tolerance',
        'original_call_count': inputs['plan']['original_calls'], 'group_iteration': inputs['group_iteration'],
        'effective_baseline_schedule': {'name': schedule.__name__, 'code_filename': schedule.__code__.co_filename,
            'globals_module': schedule.__globals__['__name__']},
        'production_admission': False, 'BF16_gradient_geometry_qualified': False,
        'end_to_end_half_elapsed_verified': False}
