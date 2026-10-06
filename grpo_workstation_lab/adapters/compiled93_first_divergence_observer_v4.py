"""Consume a published one-shot trace; isolate diagnostic filesystem failures."""
import ast
import copy
from types import FunctionType

import compiled93_first_divergence_observer_v3 as previous

_scope = {**previous._scope}
for _name, _value in tuple(previous._scope.items()):
    if isinstance(_value, FunctionType) and _value.__globals__ is previous._scope:
        _scope[_name] = FunctionType(_value.__code__, _scope, _name,
            _value.__defaults__, _value.__closure__)
# The V3 failure publisher has module globals, so give it the successor state.
_scope['record_failure'] = FunctionType(previous.record_failure.__code__,
    {**previous.__dict__, '_scope': _scope}, 'record_failure')
_tree = copy.deepcopy(previous._tree)
_changes = []
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Constant) and _node.value == 'compiled93_first_divergence_observer_config_v3':
        _node.value = 'compiled93_first_divergence_observer_config_v4'
        _changes.append('V4_config_namespace')
    if isinstance(_node, ast.FunctionDef) and _node.name == 'observed_execute':
        _node.body[:0] = ast.parse('global _CONTEXT, _DISABLED').body
        guarded = next(node for node in _node.body if isinstance(node, ast.Try))
        previous.base.ownership.require(isinstance(guarded.body[-1], ast.Return)
            and ast.unparse(guarded.body[-2]).startswith('with (output /'), 'Exact final trace publication required')
        guarded.body[-1:-1] = ast.parse('_CONTEXT = None\n_DISABLED = True').body
        previous.base.ownership.require(ast.unparse(guarded.handlers[0].type) == '(KeyError, ObservationFailure)',
            'Exact post-original observer handler required')
        guarded.handlers[0].type.elts.append(ast.Name(id='OSError', ctx=ast.Load()))
        _changes.extend(['consume_successfully_published_one_shot', 'isolate_diagnostic_output_OSError'])
previous.base.ownership.require(sorted(_changes) == sorted(['V4_config_namespace',
    'consume_successfully_published_one_shot', 'isolate_diagnostic_output_OSError']), 'Exact V4 edits required')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)
install = _scope['install']
make_copy = _scope['make_copy']
