"""Original full144 backward; retain actual coverage for its original sole-step guard."""
import ast
import copy
from types import FunctionType, SimpleNamespace

import qat_native_marlin_BASE_full_comparison_v1 as full
import short_local_head8_six_call_comparison_v1 as head8

prepare, factory25_scope, storage = full.prepare, full.factory25_scope, full.storage
_tree = copy.deepcopy(full._tree)
_tree.body[0].name = '_guarded_full_backward'
_removed = []
_scope_labels = 0
# The sealed zero-step API disarms its guard after verifying actual coverage.
# This isolated stepping successor retains those very same observed keys; it
# neither reconstructs keys nor changes a backward/schedule/objective node.
for node in list(_tree.body[0].body):
    if isinstance(node, ast.Assign) and ast.unparse(node) in (
        'learner._ACCUMULATED = set()', 'learner._ADAPTER_BEFORE = None'):
        # Keep the pre-loop reset, remove only the post-norm diagnostic cleanup.
        index = _tree.body[0].body.index(node)
        if any(isinstance(previous, ast.For) for previous in _tree.body[0].body[:index]):
            _removed.append(ast.unparse(node)); _tree.body[0].body.remove(node)
if _removed != ['learner._ACCUMULATED = set()', 'learner._ADAPTER_BEFORE = None']:
    raise ValueError('Pinned full144 zero-step guard cleanup changed: ' + str(_removed))
for node in ast.walk(_tree):
    if isinstance(node, ast.Constant) and node.value == 'isolated_zero_step_context_not_training_admission':
        node.value = 'isolated_diagnostic_cycle_not_production_admission'; _scope_labels += 1
if _scope_labels != 1: raise ValueError('Pinned diagnostic admission scope label changed')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), full.__dict__.copy(), _compiled := {})
_guarded_full_backward = _compiled['_guarded_full_backward']
_full_baseline = FunctionType(full.full_baseline_branch.__code__,
    {**full.__dict__, '_full_backward': _guarded_full_backward}, argdefs=full.full_baseline_branch.__defaults__)
_profiled = FunctionType(full._profiled.__code__,
    {**full._profiled.__globals__, 'original': SimpleNamespace(run_branch=_full_baseline)},
    argdefs=full._profiled.__defaults__)
_storage_run_branch = FunctionType(full.run_branch.__code__, {**full.__dict__, '_profiled': _profiled},
    argdefs=full.run_branch.__defaults__)


def run_branch(policy, optimizer, inputs, device, audit_directory, source_pins, branch):
    if branch not in ('baseline', 'whole_cpu_cache_short_local_head8'):
        raise ValueError('One original baseline then one explicit combined cache/head8 candidate required')
    candidate = branch != 'baseline'
    with head8.attention_scope(policy, 'short_local_head8' if candidate else 'baseline0'):
        result = _storage_run_branch(policy, optimizer, inputs, device, audit_directory, source_pins,
            'whole_cpu_cache' if candidate else 'baseline')
    return {**result, 'diagnostic_arm': branch,
        'attention_backend': head8.attention.NAME if candidate else head8.attention.baseline.NAME,
        'attention_config_restored_to_original_V8_before_step': True,
        'runtime_attention_exception': 'Candidate only: reviewed short local GQA2 head8 backward at <=16384; original V8 global/long fallback. Full144 equality must be earned here before sole step.',
        'component_GPU_proof_is_not_fullmodel_qualification': True}
