"""Sealed V1/V2 objective and scope, with actual fresh campaign counter2..6."""
import ast
import inspect
from types import FunctionType

import exact_prefix_factory25_zero_step_benchmark_v1 as _prefix_benchmark_source_v3
import exact_prefix_factory25_zero_step_benchmark_v2 as _numeric_scope_source_v3

for name, value in _prefix_benchmark_source_v3.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _prefix_benchmark_source_v3.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _prefix_benchmark_source_v3.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

factory25_scope = _numeric_scope_source_v3.factory25_scope
_counter_changes = {'domain': 0, 'fresh': 0, 'prepared_counter': 0, 'result_counter': 0}


class ActualCampaignCounter(ast.NodeTransformer):
    def visit_Compare(self, node):
        if ast.unparse(node) == "manifest['iteration'] != 2":
            _counter_changes['domain'] += 1
            return ast.parse("type(manifest['iteration']) is not int or manifest['iteration'] not in (2, 3, 4, 5, 6)", mode='eval').body
        return self.generic_visit(node)

    def visit_If(self, node):
        node = self.generic_visit(node)
        if ast.unparse(node.test) == "metadata['updates_completed'] != 1":
            _counter_changes['fresh'] += 1
            return [node, ast.parse("if learner.old.file_sha256(prepared) in metadata['applied_prepared_sha256']:\n"
                "    raise ValueError('Fresh unconsumed benchmark group required')").body[0]]
        return node

    def visit_Return(self, node):
        node = self.generic_visit(node)
        if isinstance(node.value, ast.Dict) and any(isinstance(key, ast.Constant)
                and key.value == 'zero_variance' for key in node.value.keys):
            _counter_changes['prepared_counter'] += 1
            node.value.keys.append(ast.Constant('group_iteration'))
            node.value.values.append(ast.parse("manifest['iteration']", mode='eval').body)
        return node

    def visit_Dict(self, node):
        node = self.generic_visit(node)
        for index, (key, value) in enumerate(zip(node.keys, node.values)):
            if isinstance(key, ast.Constant) and key.value == 'group_iteration':
                if isinstance(value, ast.Constant) and value.value == 2:
                    _counter_changes['result_counter'] += 1
                    node.values[index] = ast.parse("inputs['group_iteration']", mode='eval').body
        return node


_prepare_tree_v3 = ast.parse(inspect.getsource(_prefix_benchmark_source_v3.prepare))
_run_tree_v3 = ast.parse(inspect.getsource(_prefix_benchmark_source_v3.run))
_run_tree_v3.body[0].name = '_run_v3'
for tree in (_prepare_tree_v3, _run_tree_v3):
    exec(compile(ast.fix_missing_locations(ActualCampaignCounter().visit(tree)), __file__, 'exec'), globals())
if _counter_changes != {'domain': 1, 'fresh': 1, 'prepared_counter': 2, 'result_counter': 1}:
    raise ValueError('Pinned prefix API campaign-counter structure changed')


def run(policy, optimizer, inputs, device, audit_directory, source_pins):
    if type(inputs.get('group_iteration')) is not int or not 2 <= inputs['group_iteration'] <= 6:
        raise ValueError('Actual prespecified campaign iteration2..6 required')
    with factory25_scope():
        result = _run_v3(policy, optimizer, inputs, device, audit_directory, source_pins)
    return {**result, 'group_iteration': inputs['group_iteration']}
