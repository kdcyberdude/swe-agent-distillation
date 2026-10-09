"""Append-only earned-prefix routes for the exact completed seed2 CPU export."""
import ast
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_base_epoch_remaining_binder_resume_20261008 as prior

SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = '4437b4a4743b1aa27b09acaa2c9a5f64c7c1b789cf9d3e52679c3851df4c134f'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
    raise ValueError('Frozen exact original remaining-prefix binder changed')


def tree(maximum):
    prefix = prior.names(maximum); tree, _, _ = prior.tree(maximum)
    routes = {prefix + '-preparation-v1.json': prefix + '-preparation-v2.json',
        prefix + '-admitted-plan-v2.json': prefix + '-admitted-plan-v3.json'}
    seams = {key: 0 for key in routes}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in routes:
            seams[node.value] += 1; node.value = routes[node.value]
    if set(seams.values()) != {1}: raise ValueError('Exact two remaining-prefix metadata routes changed')
    return ast.fix_missing_locations(tree), seams, routes


def prepared(maximum):
    namespace = {'__name__': '_grpo31_earned_remaining_prefix_v2', '__file__': str(Path(__file__).resolve())}
    def gate(spec):
        prior.prefix_gate(spec, namespace)
        if 'fixed_earned_seed2_export' in spec:
            namespace['require'](spec['exports'][2] == spec['fixed_earned_seed2_export'], 'Exact newly earned original seed2 export retained once')
    namespace['prefix_gate'] = gate
    exec(compile(tree(maximum)[0], __file__, 'exec'), namespace)
    return namespace


def main():
    namespace = {**prior.main.__globals__, 'prepared': prepared, '__file__': __file__}
    function = FunctionType(prior.main.__code__, namespace, prior.main.__name__, prior.main.__defaults__, prior.main.__closure__)
    function.__kwdefaults__ = prior.main.__kwdefaults__
    return function()


if __name__ == '__main__': main()
