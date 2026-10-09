"""Clean held TRAIN metadata routes; frozen original persistent execute retained."""
import ast
import hashlib
import json
from pathlib import Path
from types import FunctionType

import grpo31_base_epoch_remaining_binder_TRAIN_supervisor_resume_20261008 as prior

if hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest() != 'd89ca5ffc8d42a22a756724bd9fbfcfb7d6ed1a7aecbff22e73591b99bca5252':
    raise ValueError('Frozen original TRAIN persistent source changed')
names = prior.names
prescribed_gate = prior.prescribed_gate
SCOPE = prior.SCOPE
PRESPEC = prior.PRESPEC
PRESPEC_SHA = prior.PRESPEC_SHA


def prepared(epoch):
    namespace = prior.prepared(epoch); prefix = names(epoch)
    namespace.update(__file__=str(Path(__file__).resolve()), PREPARATION=prior.HERE / (prefix + '-preparation-v2.json'))
    tree = prior.tree(epoch)[0]
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'queue_admission')
    seams = 0
    for node in ast.walk(function):
        if isinstance(node, ast.Constant) and node.value == prefix + '-admitted-plan-v2.json':
            node.value = prefix + '-admitted-plan-v3.json'; seams += 1
    if seams != 1: raise ValueError('Exactly one new actual held metadata route required')
    exec(compile(ast.Module(body=[function], type_ignores=[]), __file__, 'exec'), namespace)
    return namespace


def main():
    namespace = dict(prior.main.__globals__, prepared=prepared)
    function = FunctionType(prior.main.__code__, namespace, prior.main.__name__, prior.main.__defaults__, prior.main.__closure__)
    function.__kwdefaults__ = prior.main.__kwdefaults__
    return function()


if __name__ == '__main__': main()
