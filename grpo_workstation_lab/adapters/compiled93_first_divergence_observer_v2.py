"""V1 row-copy observation with actual M≤8 and all-PP request provenance."""
import ast
import inspect
from types import FunctionType

import compiled93_first_divergence_observer_v1 as previous

_scope = {**previous.__dict__}
for _name, _value in tuple(previous.__dict__.items()):
    if isinstance(_value, FunctionType) and _value.__globals__ is previous.__dict__:
        _scope[_name] = FunctionType(_value.__code__, _scope, _name,
            _value.__defaults__, _value.__closure__)

_tree = ast.parse(inspect.getsource(previous.make_copy))
_changes = []
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Compare) and ast.unparse(_node) == 'value.shape[0] != 8':
        _node.ops = [ast.NotIn()]
        _node.comparators = [ast.Tuple(elts=[ast.Constant(n) for n in (1, 2, 4, 8)], ctx=ast.Load())]
        _changes.append('actual_small_M_guard')
    if isinstance(_node, ast.Assign) and ast.unparse(_node) == 'M, row = (8, 0)':
        _node.value = ast.Tuple(elts=[ast.Call(func=ast.Name(id='int', ctx=ast.Load()),
            args=[ast.Subscript(value=ast.Attribute(value=ast.Name(id='value', ctx=ast.Load()), attr='shape', ctx=ast.Load()),
                slice=ast.Constant(0), ctx=ast.Load())], keywords=[]), ast.Constant(0)], ctx=ast.Load())
        _changes.append('record_actual_M')
previous.ownership.require(sorted(_changes) == ['actual_small_M_guard', 'record_actual_M'],
    'Exact two V1 capture-geometry edits required')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)

_tree = ast.parse(inspect.getsource(previous.install))
_changes = []
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Constant) and _node.value == 'compiled93_first_divergence_observer_config_v1':
        _node.value = 'compiled93_first_divergence_observer_config_v2'
        _changes.append('V2_config_namespace')
    if isinstance(_node, ast.Constant) and _node.value == '_grpo_v2_requests':
        _node.value = '_grpo_trace_provenance'
        _changes.append('all_PP_actual_before_request_provenance')
previous.ownership.require(sorted(_changes) == ['V2_config_namespace', 'all_PP_actual_before_request_provenance'],
    'Exact V2 config and all-PP witness edits required')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)
install = _scope['install']
make_copy = _scope['make_copy']
