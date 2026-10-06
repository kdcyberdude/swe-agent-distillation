"""Original full144 backward; retain actual coverage for its original sole-step guard."""
import ast
import copy
from types import FunctionType, SimpleNamespace

import qat_native_marlin_BASE_full_comparison_v1 as full

prepare, factory25_scope, storage = full.prepare, full.factory25_scope, full.storage
_tree = copy.deepcopy(full._tree)
_tree.body[0].name = '_guarded_full_backward'
_removed = []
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
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), full.__dict__.copy(), _compiled := {})
_guarded_full_backward = _compiled['_guarded_full_backward']
_full_baseline = FunctionType(full.full_baseline_branch.__code__,
    {**full.__dict__, '_full_backward': _guarded_full_backward}, argdefs=full.full_baseline_branch.__defaults__)
_profiled = FunctionType(full._profiled.__code__,
    {**full._profiled.__globals__, 'original': SimpleNamespace(run_branch=_full_baseline)},
    argdefs=full._profiled.__defaults__)
run_branch = FunctionType(full.run_branch.__code__, {**full.__dict__, '_profiled': _profiled},
    argdefs=full.run_branch.__defaults__)
