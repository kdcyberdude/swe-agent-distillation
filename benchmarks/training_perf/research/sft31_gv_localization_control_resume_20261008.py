"""Original explicit-control AST plus passive P/partial observers only."""
import ast
import copy
from pathlib import Path


def control_tree(source):
    tree=ast.parse(source)
    function=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='explicit_control'))
    seams=dict(probability=0,partial=0,score=0)
    for node in ast.walk(function):
        if isinstance(node,ast.For):
            for i,child in enumerate(node.body):
                if isinstance(child,ast.Assign) and ast.unparse(child)=='p = p / p.sum(-1, keepdim=True)':
                    node.body.insert(i+1,ast.parse('p = observe_probability(p, first, last)').body[0]);seams['probability']+=1;break
            for i,child in enumerate(node.body):
                if isinstance(child,ast.Expr) and isinstance(child.value,ast.Call) and ast.unparse(child.value.func)=='score.masked_fill_':
                    node.body.insert(i+1,ast.parse('observe_score(score, first, last)').body[0]);seams['score']+=1;break
        if isinstance(node,ast.Call) and ast.unparse(node.func)=='gv.add_':
            assert len(node.args)==1
            node.args[0]=ast.Call(func=ast.Name(id='observe_partial',ctx=ast.Load()),args=[node.args[0],ast.Name(id='first',ctx=ast.Load()),ast.Name(id='last',ctx=ast.Load())],keywords=[])
            seams['partial']+=1
    assert seams==dict(probability=1,partial=1,score=1)
    return ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))


def make_control(operation,observe_probability,observe_partial,observe_score):
    namespace=dict(operation.__dict__,observe_probability=observe_probability,observe_partial=observe_partial,observe_score=observe_score)
    exec(compile(control_tree(Path(operation.__file__).read_text()),operation.__file__+':passive-P-and-partials','exec'),namespace)
    return namespace['explicit_control']
