"""Strict one-draft adapters; retain the original runtime and ledger checks."""
import ast
from copy import deepcopy
import hashlib
from pathlib import Path

import inference_adk_qat_mtp_compatibility as runtime
import inference_adk_qat_mtp_positions_witness as positions

PINS = {
    'inference_adk_qat_mtp_compatibility.py': 'f454963e9034e5c3bcc51380bf10e5f47d347608bd071dc9bf5ffd8550bc4459',
    'inference_adk_qat_mtp_positions_witness.py': '6416186752af94c390340b0909b08ca35856f0930d712f3797ba611d0919c608'}
DERIVATIONS = {}


def _one(function, module):
    path = Path(module.__file__)
    if hashlib.sha256(path.read_bytes()).hexdigest() != PINS[path.name]:
        raise ValueError('Original native MTP runtime/ledger source changed')
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == function.__name__)
    before = deepcopy(node)
    defaults = [value for name, value in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True)
                if name.arg == 'draft_tokens' and isinstance(value, ast.Constant) and value.value == 2]
    tuples = [n for n in ast.walk(node) if isinstance(n, ast.Tuple)
              and all(isinstance(item, ast.Constant) for item in n.elts)
              and [item.value for item in n.elts] == [2, 4]]
    if len(defaults) != 1 or len(tuples) != 1:
        raise ValueError('Original native draft-depth guards changed')
    defaults[0].value = 1
    original_elts = tuples[0].elts
    tuples[0].elts = [ast.Constant(1)]
    derived = deepcopy(node)
    defaults[0].value = 2
    tuples[0].elts = original_elts
    if ast.dump(node, include_attributes=False) != ast.dump(before, include_attributes=False):
        raise ValueError('Undeclared native runtime/ledger change')
    namespace = dict(function.__globals__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[derived], type_ignores=[])),
                 '<strict-native-one-draft-'+function.__name__+'>', 'exec'), namespace)
    DERIVATIONS[function.__name__] = dict(source_sha256=PINS[path.name],
        exact_original_AST_inverse=True, default_depth=1, allowed_depths=[1])
    return namespace[function.__name__]


validate_runtime = _one(runtime.validate_runtime, runtime)
active_view = _one(positions.active_view, positions)
