"""Exactly first real original call per rank; partial zero-step cache diagnostic."""
import ast
import inspect
import math
from pathlib import Path
import time
from types import FunctionType, SimpleNamespace

import exact_prefix_factory25_same_state_comparison_v1 as baseline
import exact_prefix_factory25_zero_step_benchmark_v1 as _partial_template_v1
import qat_native_marlin_short_CPU_cache_comparison_v1 as full

storage = full.storage
factory25_scope = baseline.factory25_scope
planner = baseline.planner
require_replicated_head = baseline.require_replicated_head


def selected_schedule(rollouts, advantages, rank):
    original = baseline.effective_schedule(rollouts, advantages, rank)
    return [next(entry for entry in original if entry[3])]


def selected_keys(inputs):
    import resum_grpo_training_native_value_v4 as learner
    keys = {learner.call_key(rollout, segment) for rank in range(6)
        for rollout, segment, _, _ in selected_schedule(inputs['rollouts'], inputs['advantages'], rank)}
    if None in keys or len(keys) != 6:
        raise ValueError('Exactly first real original call on each of six ranks required')
    return keys


def prepare(*args):
    inputs = baseline.prepare(*args)
    if not inputs['zero_variance']:
        inputs['cache_active_segments'] = [segment for rank in range(6)
            for _, segment, _, _ in selected_schedule(inputs['rollouts'], inputs['advantages'], rank)]
        inputs['cache_selected_keys'] = selected_keys(inputs)
    return inputs


_changes = {'schedule': 0, 'loop': 0, 'coverage': 0, 'iteration': 0, 'real_forwards': 0}


class PartialCalls(ast.NodeTransformer):
    def visit_Assign(self, node):
        text = ast.unparse(node)
        if text == 'schedule = chain_schedule(plan, rank)':
            _changes['schedule'] += 1
            return ast.parse("schedule = selected_schedule(inputs['rollouts'], inputs['advantages'], rank)").body[0]
        if text == 'parity = learner.audit_rollout_parity(policy, original, device)':
            _changes['coverage'] += 1
            # The full native-map check and all-original-action audit precede
            # this limited gradient-coverage expectation.
            return [node, ast.parse('expected = selected_keys(inputs)').body[0]]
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
                    raise ValueError('Pinned original API counter changed')
                _changes['iteration'] += 1
                node.values[index] = ast.parse("inputs['group_iteration']", mode='eval').body
            if isinstance(key, ast.Constant) and key.value == 'real_chain_forwards':
                _changes['real_forwards'] += 1
                key.value = 'real_call_forwards'
                node.values[index] = ast.parse('sum(real for _, _, _, real in schedule)', mode='eval').body
        return node


_tree = ast.parse(inspect.getsource(_partial_template_v1.run))
_tree.body[0].name = '_partial_backward'
exec(compile(ast.fix_missing_locations(PartialCalls().visit(_tree)), __file__, 'exec'), globals())
if _changes != {'schedule': 1, 'loop': 1, 'coverage': 1, 'iteration': 1, 'real_forwards': 1}:
    raise ValueError('Pinned partial-call diagnostic structure changed')


def partial_baseline_branch(policy, optimizer, inputs, device, audit_directory, source_pins, branch):
    import resum_grpo_training_native_value_v4 as learner
    if branch != 'baseline' or type(inputs.get('group_iteration')) is not int or not 2 <= inputs['group_iteration'] <= 6:
        raise ValueError('Only actual checkpoint1 fresh iteration2..6 partial baseline allowed')
    if selected_keys(inputs) != inputs['cache_selected_keys']:
        raise ValueError('Prespecified first-call selection changed')
    with factory25_scope():
        result = _partial_backward(policy, optimizer, inputs, device, audit_directory, source_pins)
    rollout, segment, _, _ = selected_schedule(inputs['rollouts'], inputs['advantages'], result['rank'])[0]
    full_schedule = baseline.effective_schedule(inputs['rollouts'], inputs['advantages'], result['rank'])
    selected_index = next(index for index, entry in enumerate(full_schedule) if entry[3])
    if result['losses'] != [baseline.expected_losses(inputs, result['rank'], 'baseline', device)[selected_index]]:
        raise RuntimeError('Partial loss differs from the unchanged original native objective term')
    return {**result, 'status': 'partial_first_real_call_per_rank_zero_step_backward_complete',
        'partial_workload': True, 'complete_group_backward': False, 'complete_cycle_verified': False,
        'original_group_calls': inputs['plan']['original_calls'], 'selected_original_calls': 6,
        'selected_call_keys': sorted(inputs['cache_selected_keys']),
        'local_selected_call_key': learner.call_key(rollout, segment),
        'original_native_objective_loss_exact': True, 'production_admission': False,
        'end_to_end_half_elapsed_verified': False}


_profiled_partial = FunctionType(full.run_branch.__code__,
    {**full.__dict__, 'original': SimpleNamespace(run_branch=partial_baseline_branch)}, argdefs=full.run_branch.__defaults__)


def run_branch(*args):
    return {**_profiled_partial(*args), 'partial_workload': True, 'complete_group_backward': False,
        'complete_cycle_verified': False, 'full_K6_speed_qualification': False,
        'selected_forward_output_scope': 'Exactly six selected original calls; full original group denominators/advantages unchanged.'}
