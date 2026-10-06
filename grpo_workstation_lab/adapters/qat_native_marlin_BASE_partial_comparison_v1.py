"""Historical group1, initial factory25 state, six-call storage diagnostic only."""
import ast
import copy
import math
from pathlib import Path
import time
from types import FunctionType, SimpleNamespace

import qat_native_marlin_short_CPU_cache_partial_comparison_v1 as partial

storage = partial.storage
factory25_scope = partial.factory25_scope
planner = partial.planner
require_replicated_head = partial.require_replicated_head
selected_schedule = partial.selected_schedule
selected_keys = partial.selected_keys


def prepare(prepared, provenance, native_current):
    import resum_grpo_training_native_value_v4 as learner
    learner.configure_policy_factory('qat_bf16_recomputed_policy_v25')
    packet = learner.plain_json.loads(learner.SOURCE_RECORD.read_text())
    if any(learner.old.file_sha256(learner.ROOT / name) != digest
        for name, digest in packet['source_sha256'].items()):
        raise ValueError('Frozen V4 source graph changed')
    proof = learner.verify_preparation(prepared, provenance, '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20')
    rollouts = learner.validate_rollouts(prepared, 'base', proof['source_model_sha256'], 32768)
    group = learner.checked_link(proof['complete_group_binding'])
    manifest = learner.checked_link({'path': str(provenance.parent / 'manifest.json'), 'sha256': group['manifest_sha256']})
    if (manifest['id'] != 'FRESHHEADK6FASTAPI5BOOT3' or manifest['iteration'] != 1
        or manifest['partition'] != 'train' or manifest['binding']['policy']['version'] != 'base'
        or manifest['binding']['policy']['checkpoint'] != rollouts[0].policy_checkpoint):
        raise ValueError('Only actual historical initial BASE group1 diagnostic allowed')
    advantages = learner.old.resum.rollout_advantages(rollouts)
    if not any(advantages.values()):
        raise ValueError('Original mixed-reward group1 required; no reward-based retry')
    learner.verify_native_values(native_current)
    records = learner.plain_json.loads(prepared.read_text())
    plan = planner.plan(records, learner._NATIVE_VALUES, learner._GROUP['denominators'],
        learner._GROUP['interval_count'], advantages)
    for chain in plan['chains']:
        partial.baseline.prefix.validate_chain(chain)
    inputs = {'plan': plan, 'rollouts': rollouts, 'advantages': advantages, 'group_iteration': 1,
        'prepared_path': prepared, 'prepared_sha256': learner.old.file_sha256(prepared),
        'native_current_path': native_current, 'native_current_sha256': learner.old.file_sha256(native_current),
        'zero_variance': False, 'optimizer_steps': 0, 'production_admission': False,
        'initial_BASE_diagnostic': True}
    inputs['cache_active_segments'] = [segment for rank in range(6)
        for _, segment, _, _ in selected_schedule(rollouts, advantages, rank)]
    inputs['cache_selected_keys'] = selected_keys(inputs)
    return inputs


_changes = {'adapter': 0, 'counter': 0, 'message': 0}


class InitialBase(ast.NodeTransformer):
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
                    raise ValueError('Pinned diagnostic counter changed')
                _changes['counter'] += 1
                key.value = 'initial_state_updates_completed'
                value.value = 0
        return node


_tree = copy.deepcopy(partial._tree)
exec(compile(ast.fix_missing_locations(InitialBase().visit(_tree)), __file__, 'exec'), globals())
if _changes != {'adapter': 1, 'counter': 1, 'message': 1}:
    raise ValueError('Pinned six-call initial-state diagnostic structure changed')


def initial_baseline_branch(policy, optimizer, inputs, device, audit_directory, source_pins, branch):
    import resum_grpo_training_native_value_v4 as learner
    if branch != 'baseline' or inputs.get('initial_BASE_diagnostic') is not True or inputs.get('group_iteration') != 1:
        raise ValueError('Separate historical initial BASE diagnostic namespace required')
    if selected_keys(inputs) != inputs['cache_selected_keys']:
        raise ValueError('Prespecified original six-call selection changed')
    with factory25_scope():
        result = _partial_backward(policy, optimizer, inputs, device, audit_directory, source_pins)
    original = partial.baseline.effective_schedule(inputs['rollouts'], inputs['advantages'], result['rank'])
    index = next(index for index, entry in enumerate(original) if entry[3])
    if result['losses'] != [partial.baseline.expected_losses(inputs, result['rank'], 'baseline', device)[index]]:
        raise RuntimeError('Initial BASE partial loss differs from original native objective')
    rollout, segment, _, _ = selected_schedule(inputs['rollouts'], inputs['advantages'], result['rank'])[0]
    return {**result, 'status': 'initial_BASE_partial_zero_step_backward_complete',
        'initial_BASE_diagnostic': True, 'initial_adapter_sha256': inputs['initial_adapter_sha256'],
        'partial_workload': True, 'selected_original_calls': 6, 'original_group_calls': inputs['plan']['original_calls'],
        'selected_call_keys': sorted(inputs['cache_selected_keys']), 'local_selected_call_key': learner.call_key(rollout, segment),
        'original_native_objective_loss_exact': True, 'complete_group_backward': False,
        'complete_cycle_verified': False, 'full_K6_speed_qualification': False,
        'input_consumption': False, 'checkpoint_consumption': False, 'exports': 0, 'production_admission': False}


_profiled = FunctionType(partial.full.run_branch.__code__,
    {**partial.full.__dict__, 'original': SimpleNamespace(run_branch=initial_baseline_branch)},
    argdefs=partial.full.run_branch.__defaults__)


def run_branch(*args):
    return {**_profiled(*args), 'initial_BASE_diagnostic': True, 'partial_workload': True,
        'complete_group_backward': False, 'complete_cycle_verified': False, 'full_K6_speed_qualification': False,
        'selected_forward_output_scope': 'Exactly six original BASE group1 calls, original all6 advantages and interval denominators.'}
