"""One score injection seam before original mask/Torch normalization/VJP."""
import ast
from pathlib import Path

from sft31_gv_localization_control_resume_20261008 import control_tree as original_tree


def control_tree(source):
    tree=original_tree(source);count=0
    for loop in ast.walk(tree):
        if isinstance(loop,ast.For):
            for index,node in enumerate(loop.body):
                if isinstance(node,ast.Assign) and ast.unparse(node)=='score = q[:, first:last] @ k.T':
                    loop.body.insert(index+1,ast.parse('score = inject_score(score, first, last)').body[0]);count+=1;break
    assert count==1
    return ast.fix_missing_locations(tree)


def make_control(operation,observe_probability,observe_partial,observe_score,inject_score):
    namespace=dict(operation.__dict__,observe_probability=observe_probability,observe_partial=observe_partial,
        observe_score=observe_score,inject_score=inject_score)
    exec(compile(control_tree(Path(operation.__file__).read_text()),operation.__file__+':consistent-score-normalization','exec'),namespace)
    return namespace['explicit_control']
