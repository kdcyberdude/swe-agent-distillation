"""All144 original BASE group1 calls, same-state zero-step cache comparison."""
import ast
import copy
import math
from pathlib import Path
import time
from types import FunctionType, SimpleNamespace

import qat_native_marlin_BASE_partial_comparison_v1 as initial

storage = initial.storage
factory25_scope = initial.factory25_scope
planner = initial.planner
require_replicated_head = initial.require_replicated_head
effective_schedule = initial.partial.baseline.effective_schedule


def prepare(*args):
    inputs = initial.prepare(*args)
    # Complete preparation/native values/advantages/plan remain identical.
    # Bounds must cover every original call, not the partial selected six.
    del inputs['cache_active_segments']
    del inputs['cache_selected_keys']
    return inputs


_changes = {'adapter': 0, 'counter': 0, 'message': 0}


class InitialFull(ast.NodeTransformer):
    def visit_Subscript(self, node):
        if ast.unparse(node) == "inputs['checkpoint_metadata']['adapter_sha256']":
            _changes['adapter'] += 1
            return ast.parse("inputs['initial_adapter_sha256']", mode='eval').body
        return self.generic_visit(node)

    def visit_Constant(self, node):
        if node.value == 'Restored adapter differs from immutable checkpoint1':
            _changes['message'] += 1
            node.value = 'Initial unchanged factory25 BASE adapter differs'
        return node

    def visit_Dict(self, node):
        node = self.generic_visit(node)
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and key.value == 'checkpoint_updates_completed':
                if not isinstance(value, ast.Constant) or value.value != 1:
                    raise ValueError('Pinned full diagnostic counter changed')
                _changes['counter'] += 1
                key.value = 'initial_state_updates_completed'; value.value = 0
        return node


_tree = copy.deepcopy(initial.partial.baseline._tree)
_tree.body[0].name = '_full_backward'
exec(compile(ast.fix_missing_locations(InitialFull().visit(_tree)), __file__, 'exec'), globals())
if _changes != {'adapter': 1, 'counter': 1, 'message': 1}:
    raise ValueError('Pinned complete BASE diagnostic structure changed')


def full_baseline_branch(policy, optimizer, inputs, device, audit_directory, source_pins, branch):
    if (branch != 'baseline' or inputs.get('initial_BASE_diagnostic') is not True
        or inputs.get('group_iteration') != 1 or 'cache_active_segments' in inputs
        or 'cache_selected_keys' in inputs):
        raise ValueError('Complete original historical BASE group1 required; partial selection forbidden')
    with factory25_scope():
        result = _full_backward(policy, optimizer, inputs, device, audit_directory, source_pins)
    if result['losses'] != initial.partial.baseline.expected_losses(inputs, result['rank'], 'baseline', device):
        raise RuntimeError('Complete BASE loss differs from original native objective terms')
    return {**result, 'status': 'initial_BASE_complete_group_zero_step_backward_complete',
        'initial_BASE_diagnostic': True, 'initial_adapter_sha256': inputs['initial_adapter_sha256'],
        'partial_workload': False, 'original_group_calls': inputs['plan']['original_calls'],
        'selected_original_calls': inputs['plan']['original_calls'], 'selection': 'all_original_calls',
        'original_native_objective_loss_exact': True, 'complete_group_backward': True,
        'complete_cycle_verified': False, 'full_K6_speed_qualification': False,
        'input_consumption': False, 'checkpoint_consumption': False, 'exports': 0,
        'end_to_end_half_elapsed_verified': False, 'production_admission': False}


_profiled = FunctionType(initial.partial.full.run_branch.__code__,
    {**initial.partial.full.__dict__, 'original': SimpleNamespace(run_branch=full_baseline_branch)},
    argdefs=initial.partial.full.run_branch.__defaults__)


def run_branch(policy, optimizer, inputs, device, audit_directory, source_pins, branch):
    import torch
    requested = inputs['control_deterministic_algorithms']
    if (torch.are_deterministic_algorithms_enabled() != requested
        or torch.is_deterministic_algorithms_warn_only_enabled()):
        raise ValueError('Same actual resolved COMMON backend required for both full branches')
    return {**_profiled(policy, optimizer, inputs, device, audit_directory, source_pins, branch),
        'control_deterministic_algorithms': requested, 'control_deterministic_warn_only': False,
        'partial_workload': False, 'complete_group_backward': True,
        'complete_cycle_verified': False, 'full_K6_speed_qualification': False,
        'selected_forward_output_scope': 'All144 original BASE group1 calls/actions; unchanged all6 advantages and complete interval denominators.'}
