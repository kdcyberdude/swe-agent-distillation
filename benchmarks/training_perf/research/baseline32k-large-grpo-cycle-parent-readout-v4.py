"""Original CURRENT chunks use the actual parent receipt; no synthetic receipt."""
import ast
import copy
from types import FunctionType

prior = __import__('baseline32k-large-grpo-cycle-parent-readout-v3')
HERE, PARENT, prepared, audit = prior.HERE, prior.PARENT, prior.prepared, prior.audit


def chunk_tree():
    tree, seams = prior.original.export_chunk.__globals__['chunk_tree']()
    baseline = copy.deepcopy(tree); changed = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and ast.unparse(node) == "JOB / 'receipt.json'":
            changed.append((node, node.left))
            node.left = ast.Name(id='_actual_parent_JOB', ctx=ast.Load())
    if len(changed) != 1:
        raise ValueError('One original CURRENT assessor receipt hash must name the actual parent')
    rewritten = copy.deepcopy(tree)
    for node, original in changed: node.left = original
    if ast.dump(tree) != ast.dump(baseline):
        raise ValueError('Original assessor math/guards changed outside actual receipt metadata')
    return ast.fix_missing_locations(rewritten), seams


original = prior.original.export_chunk
_export = FunctionType(original.__code__, dict(original.__globals__, chunk_tree=chunk_tree),
    original.__name__, original.__defaults__, original.__closure__)
_export.__kwdefaults__ = original.__kwdefaults__


def export_chunk(spec, namespace):
    namespace['_actual_parent_JOB'] = PARENT
    return _export(spec, namespace)


original = prior.admitted_path
before, after = '-admitted-v3.json', '-admitted-v4.json'
if original.__code__.co_consts.count(before) != 1:
    raise ValueError('One fresh original CPU AP filename route')
code = original.__code__.replace(co_consts=tuple(after if value == before else value for value in original.__code__.co_consts))
admitted_path = FunctionType(code, original.__globals__, original.__name__, original.__defaults__, original.__closure__)
admitted_path.__kwdefaults__ = original.__kwdefaults__
original = prior.admission
before, after = '-PREP-v3.json', '-PREP-v4.json'
if original.__code__.co_consts.count(before) != 1:
    raise ValueError('One fresh original CPU PREP filename route')
code = original.__code__.replace(co_consts=tuple(after if value == before else value for value in original.__code__.co_consts))
admission = FunctionType(code, dict(original.__globals__, admitted_path=admitted_path),
    original.__name__, original.__defaults__, original.__closure__)
admission.__kwdefaults__ = original.__kwdefaults__


if __name__ == '__main__':
    body = prior.original.prior.prior.main
    namespace = dict(body.__globals__, prepared=prepared, admission=admission, audit=audit,
        export_chunk=export_chunk)
    main = FunctionType(body.__code__, namespace, body.__name__, body.__defaults__, body.__closure__)
    main.__kwdefaults__ = body.__kwdefaults__
    main()
