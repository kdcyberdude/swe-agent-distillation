"""Original execute namespace with its exact inherited resource binding."""
import ast
import builtins
import copy
import dis
import hashlib
from pathlib import Path
from types import CodeType, FunctionType

import grpo31_base_epoch_next_supervisor_v2_resume_20261008 as prior

SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = '111b55bfbfb603e422c1db7a674f17ccd89aa0877ed468dd882b5d290bad1f23'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
    raise ValueError('Frozen execute CLI supervisor changed')
names = prior.names
partial_gate = prior.partial_gate
resource = prior.prior.prior.resource


def unresolved_globals(namespace):
    """Check each function's own globals, recursively including nested code."""
    missing = {}; code_count = 0
    def inspect(code, scope, label):
        nonlocal code_count
        code_count += 1
        absent = sorted({instruction.argval for instruction in dis.get_instructions(code)
            if instruction.opname == 'LOAD_GLOBAL' and instruction.argval not in scope
            and not hasattr(builtins, instruction.argval)})
        if absent: missing[label] = absent
        for child in code.co_consts:
            if isinstance(child, CodeType): inspect(child, scope, label + '.' + child.co_name)
    for name, value in namespace.items():
        if isinstance(value, FunctionType): inspect(value.__code__, value.__globals__, name)
    return dict(code_objects=code_count, missing=missing)


def tree(index):
    result, _, _ = prior.tree(index); result = copy.deepcopy(result)
    prefix = names(index)
    replacements = {prefix + '-preparation-v2.json': prefix + '-preparation-v3.json',
                    prefix + '-admitted-plan-v3.json': prefix + '-admitted-plan-v4.json'}
    seams = {name: 0 for name in replacements}
    for node in ast.walk(result):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in replacements:
            seams[node.value] += 1; node.value = replacements[node.value]
    if set(seams.values()) != {1}: raise ValueError('Exact fresh global-binding metadata routes required')
    return ast.fix_missing_locations(result), seams, replacements


def prepared(index):
    source_tree, _, _ = tree(index)
    namespace = {'__name__': '_grpo31_original_next_attempt_v3', '__file__': str(Path(__file__).resolve()),
        'partial_gate': partial_gate, 'inspection_safe_drain': prior.prior.prior.inspection_safe_drain,
        'resource': resource}
    exec(compile(source_tree, __file__, 'exec'), namespace)
    for label, scope in (('worker', namespace), ('service', vars(namespace['service'])), ('authority', vars(namespace['d']))):
        audit = unresolved_globals(scope)
        if audit['missing']: raise ValueError('Unresolved original ' + label + ' globals: ' + repr(audit['missing']))
    return namespace


def main():
    # Preserve the tested original run/capacity/default-off argparse body.
    namespace = {**prior.main.__globals__, 'prepared': prepared, '__file__': __file__}
    function = FunctionType(prior.main.__code__, namespace, prior.main.__name__, prior.main.__defaults__, prior.main.__closure__)
    function.__kwdefaults__ = prior.main.__kwdefaults__
    return function()


if __name__ == '__main__': main()
