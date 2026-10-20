"""Exact original first-offer audit with the fixed 768-lane heterogeneous layout."""
import ast
from copy import deepcopy
import hashlib
from pathlib import Path

import inference_adk_qat_initial_load_audit as original

BATCHES=(144,144,112,112,112,144)


def transform(source):
    node=next(node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef) and node.name=='run')
    before=deepcopy(node)
    ranges=[call for call in ast.walk(node) if isinstance(call,ast.Call)
        and isinstance(call.func,ast.Name) and call.func.id=='range'
        and len(call.args)==1 and isinstance(call.args[0],ast.Constant) and call.args[0].value==128]
    declared=[keyword for keyword in ast.walk(node) if isinstance(keyword,ast.keyword)
        and keyword.arg=='declared_lanes' and isinstance(keyword.value,ast.Constant) and keyword.value.value==128]
    if len(ranges)!=1 or len(declared)!=1:
        raise ValueError('Original first-offer lane guards changed')
    value=ast.parse('_batches[rank]',mode='eval').body
    ranges[0].args[0]=deepcopy(value);declared[0].value=deepcopy(value)
    derived=deepcopy(node)
    ranges[0].args[0]=ast.Constant(128);declared[0].value=ast.Constant(128)
    if ast.dump(node,include_attributes=False)!=ast.dump(before,include_attributes=False):
        raise ValueError('Undeclared first-offer audit change')
    return ast.fix_missing_locations(ast.Module(body=[derived],type_ignores=[]))


def run(index,occupancy,warmup,output):
    path=Path(original.__file__)
    tree=transform(path.read_text())
    namespace=dict(vars(original),_batches=BATCHES)
    exec(compile(tree,'<fixed-total-balanced-first-offer-audit>','exec'),namespace)
    namespace['run'](index,occupancy,warmup,output)
    proof=dict(original_source=str(path),original_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        wrapper_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        declared_lanes=list(BATCHES),total_lanes=sum(BATCHES),exact_original_AST_inverse=True,
        scope='Only expected rank/lane set and reported declared count differ. Original manifest identity, '
              'provider byte/hash checks, first timestamps, offered cutoffs and caveats remain. '
              'No inference/FLOP credit or continuous-readiness claim.')
    with (output/'balanced_binding.json').open('x') as stream:
        original.json.dump(proof,stream,indent=2);stream.write('\n')
