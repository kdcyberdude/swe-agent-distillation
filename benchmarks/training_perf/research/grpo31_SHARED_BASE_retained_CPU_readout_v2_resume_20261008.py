"""Original retained readout; explicit one-prompt completion request-ID seam."""
import ast
import copy
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_SHARED_BASE_retained_CPU_readout_resume_20261008 as prior

if hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest() != '3fcdfb04056cb2259a0c9cf4d04c704c9cec44a03f199c7eea48939ac490fd5a':
    raise ValueError('Frozen failed v1 CPU reader changed')


def qualified_request_id(role, body, response):
    if role == 'summary':
        return response['id']
    prior.require(role == 'capacity' and response['object'] == 'text_completion'
        and body['n'] == 1 and isinstance(body['prompt'], list) and bool(body['prompt'])
        and all(type(token) is int for token in body['prompt'])
        and len(response['choices']) == 1 and response['choices'][0]['index'] == 0,
        'Only the original single numeric prompt/one choice can bind completion item0')
    return response['id'] + '-0'


def prepared():
    namespace = dict(prior.__dict__, __file__=str(Path(__file__).resolve()),
        PREP=prior.HERE / (prior.PREFIX + '-CPU-retained-readout-preparation-v2.json'),
        ACTUAL=prior.HERE / (prior.PREFIX + '-CPU-retained-readout-admitted-plan-v2.json'),
        qualified_request_id=qualified_request_id)
    for name, value in prior.__dict__.items():
        if isinstance(value, FunctionType) and value.__globals__ is prior.__dict__:
            function = FunctionType(value.__code__, namespace, value.__name__, value.__defaults__, value.__closure__)
            function.__kwdefaults__ = value.__kwdefaults__; namespace[name] = function
    tree = ast.parse(Path(prior.__file__).read_text())
    function = copy.deepcopy(next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'receipt_case'))
    original = copy.deepcopy(function)
    seam = 0
    for node in ast.walk(function):
        if isinstance(node, ast.Compare) and ast.unparse(node) == "row['request_id'] == response['id']":
            node.comparators[0] = ast.parse('qualified_request_id(role, body, response)', mode='eval').body
            seam += 1
    if seam != 1:
        raise ValueError('Exactly one returned-terminal completion identity seam required')
    inverse = copy.deepcopy(function)
    for node in ast.walk(inverse):
        if isinstance(node, ast.Compare) and ast.unparse(node) == "row['request_id'] == qualified_request_id(role, body, response)":
            node.comparators[0] = ast.parse("response['id']", mode='eval').body
    if ast.dump(inverse, include_attributes=False) != ast.dump(original, include_attributes=False):
        raise ValueError('Receipt body changed outside one qualified completion-ID comparison')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), __file__, 'exec'), namespace)
    return namespace


if __name__ == '__main__':
    prepared()['main']()
