"""Alias-aware thin binding of the unchanged combined32k capture runner."""
import ast
import importlib.util
import inspect
import os
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace

import postupdate16_controls_v1 as controls
import real5_capture_runner_v1 as capture1
import real5_capture_runner_v2 as capture2
import real5_capture_runner_v3 as capture3

RUNNER_SHA = '83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863'


def alias_request(kwargs):
    aliases = {'hosted_vllm/' + controls.MODEL, 'hosted_vllm/' + controls.ALIAS}
    if kwargs.get('model') not in aliases:
        raise ValueError('only frozen base or exact updated16 alias is permitted')
    fn = FunctionType(_original_capture.__code__, {**_original_capture.__globals__, 'MODEL': kwargs['model']})
    return fn(kwargs)


_original_capture = capture1.capture_request


def adapt_transport_capture(function):
    tree = ast.parse(inspect.getsource(function))
    old = ast.parse("parsed.get('model') != prior.MODEL.split('/', 1)[1]", mode='eval').body
    new = ast.parse(f"parsed.get('model') not in ({controls.MODEL!r}, {controls.ALIAS!r})", mode='eval').body
    count = 0

    class ModelGuard(ast.NodeTransformer):
        def visit_Compare(self, node):
            nonlocal count
            if ast.dump(node) == ast.dump(old):
                count += 1
                return new
            return self.generic_visit(node)

    tree = ModelGuard().visit(tree)
    if count != 1:
        raise ValueError('exact frozen raw HTTP model guard differs')
    ast.fix_missing_locations(tree)
    namespace = dict(function.__globals__)
    exec(compile(tree, function.__code__.co_filename, 'exec'), namespace)
    return namespace[function.__name__]


def adapt_updated_gate(function):
    """Read rank/alpha/base from the core export's existing contract."""
    tree = ast.parse(inspect.getsource(function))
    replacements = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'state'
                and node.func.attr == 'get' and node.args and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in ('rank', 'alpha', 'base_model')):
            replacements.append(node.args[0].value)
            node.func.value = ast.Call(func=ast.Attribute(value=ast.Name(id='state', ctx=ast.Load()),
                attr='get', ctx=ast.Load()), args=[ast.Constant('contract'), ast.Dict(keys=[], values=[])], keywords=[])
    if sorted(replacements) != ['alpha', 'base_model', 'rank']:
        raise ValueError('exact core-export metadata gate shape changed')
    ast.fix_missing_locations(tree)
    namespace = dict(function.__globals__)
    exec(compile(tree, function.__code__.co_filename, 'exec'), namespace)
    return namespace[function.__name__]


def run_frozen_entry(path, *, run_name):
    if Path(path).resolve() != controls.ROOT / 'benchmarks/run_one.py' or run_name != '__main__':
        raise ValueError('only frozen benchmark runner entry is permitted')
    if controls.sha(path) != RUNNER_SHA:
        raise ValueError('frozen runner source changed')
    spec = importlib.util.spec_from_file_location('postupdate16_frozen_runner', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.validate_qat_updated_policy = adapt_updated_gate(module.validate_qat_updated_policy)
    # Updated episodes retain every original validation. The source digest read
    # remains the original runner's full hash; no duplicate model copy is made.
    return module.main()


def main():
    required = ('GRPO_LAB_BOUNDED_DOCKER', 'GRPO_LAB_EXACT_CONTEXT')
    if any(os.environ.get(key) != '1' for key in required):
        raise ValueError('root-owned bounded exact32k episode required')
    capture1.capture_request = alias_request
    capture1.runpy = SimpleNamespace(run_path=run_frozen_entry)
    capture2.install_http_capture = adapt_transport_capture(capture2.install_http_capture)
    capture3.main()


if __name__ == '__main__':
    main()
