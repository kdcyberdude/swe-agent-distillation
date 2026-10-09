"""Original endpoint reader with one queue-assigned CPU and v2 admission paths."""
import ast
import copy
import hashlib
import os
from pathlib import Path
from types import FunctionType

import sft31_time_to_equivalent_quality_resume_20261008_readout_v1 as original

ORIGINAL_SHA = '398fdc94df7ac1d22bfb33c1d6f63030881d188e1524cd6913d345d552a06344'
if hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest() != ORIGINAL_SHA:
    raise ValueError('Frozen original endpoint reader changed')


def owned_affinity():
    cores = sorted(os.sched_getaffinity(0))
    original.require(len(cores) == 1, 'Exactly one queue-assigned CPU required')
    return cores


def prepared():
    namespace = dict(original.__dict__, __file__=str(Path(__file__).resolve()),
        PREP=original.HERE / (original.STEM + 'preparation-v2.json'),
        ADMITTED=original.HERE / (original.STEM + 'admitted-plan-v2.json'),
        owned_affinity=owned_affinity)
    for name, value in original.__dict__.items():
        if isinstance(value, FunctionType) and value.__globals__ is original.__dict__:
            result = FunctionType(value.__code__, namespace, value.__name__,
                value.__defaults__, value.__closure__)
            result.__kwdefaults__ = value.__kwdefaults__
            namespace[name] = result
    source = Path(original.__file__).read_text()
    function = next(node for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == 'main')
    before = copy.deepcopy(function)
    seams = dict(affinity=0, diagnostic=0)
    changes = []
    for node in ast.walk(function):
        for field, value in ast.iter_fields(node):
            if isinstance(value, ast.List) and ast.dump(value, include_attributes=False) == ast.dump(ast.parse('[47]', mode='eval').body, include_attributes=False):
                changes.append((node, field, value))
                setattr(node, field, ast.parse('owned_affinity()', mode='eval').body)
                seams['affinity'] += 1
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    if isinstance(child, ast.List) and ast.dump(child, include_attributes=False) == ast.dump(ast.parse('[47]', mode='eval').body, include_attributes=False):
                        changes.append((value, index, child))
                        value[index] = ast.parse('owned_affinity()', mode='eval').body
                        seams['affinity'] += 1
        if isinstance(node, ast.Constant) and node.value == 'OwnedCPU47 append-only reader':
            changes.append((node, 'value', node.value))
            node.value = 'Owned one-CPU append-only reader'
            seams['diagnostic'] += 1
    routed = copy.deepcopy(function)
    for node, field, value in reversed(changes):
        if isinstance(node, list):
            node[field] = value
        else:
            setattr(node, field, value)
    if seams != {'affinity': 2, 'diagnostic': 1} or ast.dump(function, include_attributes=False) != ast.dump(before, include_attributes=False):
        raise ValueError('Original numerical/quality/state/source reader inverse failed')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[routed], type_ignores=[])),
        __file__, 'exec'), namespace)
    namespace['_v2_resource_routes'] = seams
    return namespace


if __name__ == '__main__':
    prepared()['main']()
