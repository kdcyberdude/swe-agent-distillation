"""Original-call parallel scheduling; unchanged frozen V4 model/loss/backward."""
import ast
import inspect
import math
from pathlib import Path
import time

import exact_prefix_factory25_zero_step_benchmark_v1 as _call_comparison_template_v1
import exact_prefix_factory25_zero_step_benchmark_v3 as preparation

prepare = preparation.prepare
factory25_scope = preparation.factory25_scope
planner = preparation.planner
require_replicated_head = preparation.require_replicated_head


def call_parallel_schedule(rollouts, advantages, *, rank, world_size):
    """Each original call keeps its rank; six real calls share an aligned round."""
    import resum_grpo_training_native_value_v4 as learner
    original = learner.serialized_segment_schedule(rollouts, advantages, rank=rank, world_size=world_size)
    first = rollouts[0]
    padding = learner.old.resum.Segment(first.segments[0].input_ids[:2],
        (False, True), (None, 0.), first.segments[0].resum_segment_index)
    return [original[index] if index < len(original) else (first, padding, 0., False)
        for index in range(rank, math.ceil(len(original) / 6) * 6, 6)]


def branch_schedule(rollouts, advantages, rank, branch):
    import resum_grpo_training_native_value_v4 as learner
    if branch == 'baseline':
        return learner.serialized_segment_schedule(rollouts, advantages, rank=rank, world_size=6)
    if branch == 'call_parallel':
        return call_parallel_schedule(rollouts, advantages, rank=rank, world_size=6)
    raise ValueError('Only the two prespecified comparison branches are allowed')


# Reuse all sealed input, topology, native parity, action coverage, frozen-state
# and finite-gradient checks. The only backward operation is frozen V4's exact
# backward_segment, with its existing world-size scaling and finite collective.
_changes = {'schedule': 0, 'loop': 0, 'iteration': 0, 'real_forwards': 0}


class OriginalCalls(ast.NodeTransformer):
    def visit_Assign(self, node):
        if ast.unparse(node) == 'schedule = chain_schedule(plan, rank)':
            _changes['schedule'] += 1
            return ast.parse("schedule = branch_schedule(inputs['rollouts'], inputs['advantages'], rank, branch)").body[0]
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


_tree = ast.parse(inspect.getsource(_call_comparison_template_v1.run))
_tree.body[0].name = '_run_original_calls'
_tree.body[0].args.args.append(ast.arg(arg='branch'))
exec(compile(ast.fix_missing_locations(OriginalCalls().visit(_tree)), __file__, 'exec'), globals())
if _changes != {'schedule': 1, 'loop': 1, 'iteration': 1, 'real_forwards': 1}:
    raise ValueError('Pinned original-call comparison API structure changed')


def expected_losses(inputs, rank, branch, device):
    """Recompute each original detached native objective on the same device."""
    import torch
    import resum_grpo_training_native_value_v4 as learner
    terms = {}
    for chain in inputs['plan']['chains']:
        for call in chain['call_slices']:
            native = torch.tensor(call['current_native_logprobs'], dtype=torch.float32, device=device)
            behavior = torch.tensor(call['old_logprobs'], dtype=torch.float32, device=device)
            terms[call['original_call_index']] = learner.old.resum.clipped_grpo_loss(
                native, behavior, call['advantage'], clip_epsilon=.2) / (
                call['compaction_action_count'] * call['compaction_count'])
    count = inputs['plan']['original_calls']
    if set(terms) != set(range(count)):
        raise ValueError('Every original native loss term required')
    if branch == 'baseline':
        indices = range(count)
        return [terms[index].item() if index % 6 == rank else 0. for index in indices]
    if branch != 'call_parallel':
        raise ValueError('Only the two prespecified comparison branches are allowed')
    return [terms[index].item() if index < count else 0.
        for index in range(rank, math.ceil(count / 6) * 6, 6)]


def run_branch(policy, optimizer, inputs, device, audit_directory, source_pins, branch):
    if type(inputs.get('group_iteration')) is not int or not 2 <= inputs['group_iteration'] <= 6:
        raise ValueError('Actual prespecified campaign iteration2..6 required')
    with factory25_scope():
        result = _run_original_calls(policy, optimizer, inputs, device, audit_directory, source_pins, branch)
    if result['losses'] != expected_losses(inputs, result['rank'], branch, device):
        raise RuntimeError('Observed losses differ from exact original native objective terms')
    return {**result, 'branch': branch, 'original_native_objective_loss_exact': True,
        'loss_comparison': 'Exact per-original-call native objective; no new tolerance',
        'original_call_count': inputs['plan']['original_calls'],
        'group_iteration': inputs['group_iteration'], 'production_admission': False,
        'production_call_parallel_admission': False, 'end_to_end_half_elapsed_verified': False,
        'geometry': 'Unchanged original per-call input length, head chunk128 and factory25 FSDP topology',
        'gradient_tolerance': None}
